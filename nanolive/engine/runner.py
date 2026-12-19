"""ExecutionRunner and dual-variant CUDAGraphRunner (zero host sync on hot path)."""

from __future__ import annotations

from dataclasses import dataclass
import weakref

import torch

from nanolive.context import StepMeta
from nanolive.engine.session import StreamSession
from nanolive.models.wan_dit import CausalWanDiT


class ExecutionRunner:
    """Stateless-model hot-path runner driving ``CausalWanDiT`` via static ``StepMeta``."""

    def __init__(
        self,
        dit: CausalWanDiT,
        latent_hw: tuple[int, int],
        device: torch.device | str,
    ) -> None:
        self.dit = dit
        self.wan_config = dit.config
        self.latent_hw = latent_hw
        self.device = torch.device(device)
        self.dit._freqs_on(self.device)
        _, p_h, p_w = self.wan_config.patch_size
        self.grid_hw = (latent_hw[0] // p_h, latent_hw[1] // p_w)
        self._meta_cache: dict[tuple[int, int, int], StepMeta] = {}
        self._t_vec_cache: dict[tuple[tuple[float, ...], int], torch.Tensor] = {}

    @property
    def freqs_t(self) -> torch.Tensor:
        return self.dit.freqs_t

    def get_step_meta(
        self, batch_size: int, active_frames: int, num_active_chunks: int = 1
    ) -> StepMeta:
        key = (batch_size, active_frames, num_active_chunks)
        meta = self._meta_cache.get(key)
        if meta is None:
            meta = StepMeta.allocate(
                batch_size=batch_size, active_frames=active_frames,
                grid_hw=self.grid_hw, device=self.device, num_active_chunks=num_active_chunks,
            )
            self._meta_cache[key] = meta
        return meta

    def get_frame_t_vec(self, per_chunk_steps: tuple[float, ...], chunk_frames: int, batch_size: int) -> torch.Tensor:
        """Return cached device ``[B, len(per_chunk_steps) * chunk_frames]`` tensor (zero H2D per step)."""
        key = (per_chunk_steps, chunk_frames)
        base = self._t_vec_cache.get(key)
        if base is None:
            vals = [t for t in per_chunk_steps for _ in range(chunk_frames)]
            base = torch.tensor(vals, dtype=torch.float32, device=self.device).unsqueeze(0)
            self._t_vec_cache[key] = base
        return base.expand(batch_size, -1)

    @torch.inference_mode()
    def denoise_step(
        self, x: torch.Tensor, t: torch.Tensor, session: StreamSession, meta: StepMeta, *, use_graph: bool = True
    ) -> torch.Tensor:
        del use_graph
        out = self.dit(
            x=x, t=t, context=session.context_embeds, meta=meta,
            state_pool=session.state_pool, rope_policy=session.config.rope_policy,
            camera_pose=session.active_camera_pose, action=session.active_action,
        )
        assert out is not None
        return out

    @torch.inference_mode()
    def commit_step(
        self, x_clean: torch.Tensor, t_ctx: torch.Tensor, session: StreamSession, meta: StepMeta
    ) -> None:
        self.dit(
            x=x_clean, t=t_ctx, context=session.context_embeds, meta=meta,
            state_pool=session.state_pool, rope_policy=session.config.rope_policy,
            camera_pose=session.active_camera_pose, action=session.active_action,
        )


@dataclass
class _CapturedVariant:
    x_buf: torch.Tensor
    t_buf: torch.Tensor
    cam_buf: torch.Tensor | None
    act_buf: torch.Tensor | None
    out_buf: torch.Tensor | None
    graph: torch.cuda.CUDAGraph | None = None


class CUDAGraphRunner(ExecutionRunner):
    """Dual-variant CUDA Graph runner sharing one ``graph_pool_handle()``.

    Supports static-shape camera/action buffers so interactive sessions stay
    graph-accelerated. Dead sessions are evicted via ``weakref.finalize``.
    """

    def __init__(
        self,
        dit: CausalWanDiT,
        latent_hw: tuple[int, int],
        device: torch.device | str,
        *,
        strict_sync_check: bool = True,
        clone_output: bool = False,
    ) -> None:
        super().__init__(dit, latent_hw, device)
        self.strict_sync_check = strict_sync_check
        self.clone_output = clone_output
        self._session_pools: dict[str, tuple[int, int]] = {}
        self._capture_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self._variants: dict[tuple[object, ...], _CapturedVariant] = {}
        self._watched_sessions: set[str] = set()
        self.replay_count: int = 0

    def _evict_session(self, session_id: str) -> None:
        self._watched_sessions.discard(session_id)
        self._session_pools.pop(session_id, None)
        for k in [key for key in self._variants if key[1] == session_id]:
            self._variants.pop(k, None)

    def _watch_session(self, session: StreamSession) -> None:
        sid = session.session_id
        if sid not in self._watched_sessions:
            self._watched_sessions.add(sid)
            weakref.finalize(session.state_pool.self_attn, self._evict_session, sid)

    def _get_or_capture(
        self, variant: str, x: torch.Tensor, t: torch.Tensor, session: StreamSession, meta: StepMeta
    ) -> _CapturedVariant:
        self._watch_session(session)
        cam, act = session.active_camera_pose, session.active_action
        key = (
            variant, session.session_id, x.shape[0], x.shape[2], meta.num_active_chunks,
            tuple(cam.shape) if cam is not None else None,
            tuple(act.shape) if act is not None else None,
        )
        entry = self._variants.get(key)
        if entry is not None:
            return entry

        x_buf, t_buf = x.clone(), t.clone()
        cam_buf = cam.clone() if cam is not None else None
        act_buf = act.clone() if act is not None else None
        if self.device.type != "cuda":
            entry = _CapturedVariant(x_buf, t_buf, cam_buf, act_buf, None, None)
            self._variants[key] = entry
            return entry

        assert self._capture_stream is not None
        caller_stream = torch.cuda.current_stream(self.device)
        self._capture_stream.wait_stream(caller_stream)
        prev_debug = torch.cuda.get_sync_debug_mode()
        try:
            with torch.cuda.stream(self._capture_stream):
                _ = self.dit(
                    x=x_buf, t=t_buf, context=session.context_embeds, meta=meta,
                    state_pool=session.state_pool, rope_policy=session.config.rope_policy,
                    camera_pose=cam_buf, action=act_buf,
                )
                if self.strict_sync_check:
                    torch.cuda.set_sync_debug_mode("error")
                _ = self.dit(
                    x=x_buf, t=t_buf, context=session.context_embeds, meta=meta,
                    state_pool=session.state_pool, rope_policy=session.config.rope_policy,
                    camera_pose=cam_buf, action=act_buf,
                )
                torch.cuda.set_sync_debug_mode(prev_debug)
            self._capture_stream.synchronize()

            pool = self._session_pools.get(session.session_id)
            if pool is None:
                pool = torch.cuda.graph_pool_handle()
                self._session_pools[session.session_id] = pool
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=self._capture_stream):
                out_buf = self.dit(
                    x=x_buf, t=t_buf, context=session.context_embeds, meta=meta,
                    state_pool=session.state_pool, rope_policy=session.config.rope_policy,
                    camera_pose=cam_buf, action=act_buf,
                )
            caller_stream.wait_stream(self._capture_stream)
        finally:
            torch.cuda.set_sync_debug_mode(prev_debug)

        entry = _CapturedVariant(x_buf, t_buf, cam_buf, act_buf, out_buf, graph)
        self._variants[key] = entry
        return entry

    def _copy_inputs(self, entry: _CapturedVariant, x: torch.Tensor, t: torch.Tensor, session: StreamSession) -> None:
        entry.x_buf.copy_(x, non_blocking=True)
        entry.t_buf.copy_(t, non_blocking=True)
        if entry.cam_buf is not None and session.active_camera_pose is not None:
            entry.cam_buf.copy_(session.active_camera_pose, non_blocking=True)
        if entry.act_buf is not None and session.active_action is not None:
            entry.act_buf.copy_(session.active_action, non_blocking=True)

    @torch.inference_mode()
    def denoise_step(
        self, x: torch.Tensor, t: torch.Tensor, session: StreamSession, meta: StepMeta, *, use_graph: bool = True
    ) -> torch.Tensor:
        if not use_graph or not session.state_pool.cross_attn.layers[0].is_init:
            return super().denoise_step(x, t, session, meta)

        entry = self._get_or_capture("denoise", x, t, session, meta)
        self._copy_inputs(entry, x, t, session)
        self.replay_count += 1
        if entry.graph is not None:
            entry.graph.replay()
            assert entry.out_buf is not None
            return entry.out_buf.clone() if self.clone_output else entry.out_buf
        return super().denoise_step(entry.x_buf, entry.t_buf, session, meta)

    @torch.inference_mode()
    def commit_step(
        self, x_clean: torch.Tensor, t_ctx: torch.Tensor, session: StreamSession, meta: StepMeta
    ) -> None:
        if not session.state_pool.cross_attn.layers[0].is_init:
            super().commit_step(x_clean, t_ctx, session, meta)
            return

        entry = self._get_or_capture("commit", x_clean, t_ctx, session, meta)
        self._copy_inputs(entry, x_clean, t_ctx, session)
        self.replay_count += 1
        if entry.graph is not None:
            entry.graph.replay()
            return
        super().commit_step(entry.x_buf, entry.t_buf, session, meta)
