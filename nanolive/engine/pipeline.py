"""VAE execution pipelines: Sync (M0), Dual-Stream (M1 Mode A), and Disaggregated 2-GPU/SHM (Mode B)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import queue
import threading
from typing import Protocol

import torch

from nanolive.engine.shm import SharedMemoryRelay, ShmHandle
from nanolive.models.stream_vae import VAEStreamState


class StreamingVAEProtocol(Protocol):
    num_cache_slots: int

    def decode_chunk(self, z_chunk: torch.Tensor, state: VAEStreamState) -> torch.Tensor: ...


@dataclass
class DecodeHandle:
    """Opaque handle representing an in-flight or completed VAE decode."""

    rgb_frames: torch.Tensor | None = None
    done_event: torch.cuda.Event | None = None
    ticket_id: int = 0
    pin_d2h: bool = False


class BaseVAEPipeline(ABC):
    """Unified ``submit() -> collect()`` contract across Sync, Dual-Stream, and Disaggregated modes."""

    @abstractmethod
    def submit(self, latent_chunk: torch.Tensor, vae_state: VAEStreamState) -> DecodeHandle: ...

    @abstractmethod
    def collect(self, handle: DecodeHandle) -> torch.Tensor: ...

    def close(self) -> None:
        return None


class SyncVAEPipeline(BaseVAEPipeline):
    """M0 synchronous VAE stage."""

    def __init__(self, vae: StreamingVAEProtocol, vae_device: torch.device | str) -> None:
        self.vae = vae
        self.vae_device = torch.device(vae_device)

    @torch.inference_mode()
    def submit(self, latent_chunk: torch.Tensor, vae_state: VAEStreamState) -> DecodeHandle:
        rgb = self.vae.decode_chunk(latent_chunk.to(device=self.vae_device), vae_state)
        return DecodeHandle(rgb_frames=rgb)

    def collect(self, handle: DecodeHandle) -> torch.Tensor:
        assert handle.rgb_frames is not None
        return handle.rgb_frames


class DualStreamVAEPipeline(BaseVAEPipeline):
    """Mode A: Single-GPU ``dit_stream || vae_stream`` overlap with pinned async D2H."""

    def __init__(
        self,
        vae: StreamingVAEProtocol,
        vae_device: torch.device | str,
        *,
        pin_d2h: bool = False,
    ) -> None:
        self.vae = vae
        self.vae_device = torch.device(vae_device)
        self.pin_d2h = pin_d2h and (self.vae_device.type == "cuda")
        self._vae_stream = (
            torch.cuda.Stream(device=self.vae_device) if self.vae_device.type == "cuda" else None
        )
        self._ping_pong: list[torch.Tensor | None] = [None, None]
        self._pin_buffers: list[torch.Tensor | None] = [None, None]
        self._slot_done: list[torch.cuda.Event | None] = [None, None]
        self._slot = 0
        self.submitted_count = 0

    @torch.inference_mode()
    def submit(self, latent_chunk: torch.Tensor, vae_state: VAEStreamState) -> DecodeHandle:
        self.submitted_count += 1
        if self._vae_stream is None:
            rgb = self.vae.decode_chunk(latent_chunk.to(device=self.vae_device), vae_state)
            return DecodeHandle(rgb_frames=rgb)

        if latent_chunk.is_cuda and latent_chunk.device != self.vae_device:
            raise ValueError(
                f"DualStreamVAEPipeline is single-GPU only (latent on {latent_chunk.device}, "
                f"VAE on {self.vae_device}); use DisaggregatedVAEPipeline for 2-GPU."
            )

        dit_stream = torch.cuda.current_stream(self.vae_device)
        slot = self._slot
        self._slot ^= 1

        # Wait until previous VAE decode using this ping-pong slot has finished reading it.
        prev_evt = self._slot_done[slot]
        if prev_evt is not None:
            dit_stream.wait_event(prev_evt)

        buf = self._ping_pong[slot]
        if buf is None or buf.shape != latent_chunk.shape or buf.dtype != latent_chunk.dtype:
            buf = torch.empty(latent_chunk.shape, dtype=latent_chunk.dtype, device=self.vae_device)
            self._ping_pong[slot] = buf
        buf.copy_(latent_chunk, non_blocking=latent_chunk.is_cuda)

        latent_ready = torch.cuda.Event()
        latent_ready.record(dit_stream)
        done_evt = torch.cuda.Event()

        with torch.cuda.stream(self._vae_stream):
            self._vae_stream.wait_event(latent_ready)
            buf.record_stream(self._vae_stream)
            rgb = self.vae.decode_chunk(buf, vae_state)
            if self.pin_d2h:
                host = self._pin_buffers[slot]
                if host is None or host.shape != rgb.shape or host.dtype != rgb.dtype:
                    host = torch.empty(rgb.shape, dtype=rgb.dtype, pin_memory=True)
                    self._pin_buffers[slot] = host
                host.copy_(rgb, non_blocking=True)
                rgb = host
            done_evt.record(self._vae_stream)

        self._slot_done[slot] = done_evt
        return DecodeHandle(rgb_frames=rgb, done_event=done_evt, pin_d2h=self.pin_d2h)

    def collect(self, handle: DecodeHandle) -> torch.Tensor:
        assert handle.rgb_frames is not None
        if handle.done_event is not None:
            if handle.pin_d2h:
                handle.done_event.synchronize()
            else:
                caller_stream = torch.cuda.current_stream(self.vae_device)
                caller_stream.wait_event(handle.done_event)
                handle.rgb_frames.record_stream(caller_stream)
        return handle.rgb_frames


class DisaggregatedVAEPipeline(BaseVAEPipeline):
    """Mode B: Decoupled Stage-2 VAE worker (2-GPU P2P or zero-pickle SHM relay)."""

    def __init__(
        self,
        vae: StreamingVAEProtocol,
        vae_device: torch.device | str,
        *,
        use_shm: bool | None = None,
    ) -> None:
        self.vae = vae
        self.vae_device = torch.device(vae_device)
        self.use_shm = (self.vae_device.type != "cuda") if use_shm is None else use_shm
        self.relay = SharedMemoryRelay()
        self._in_q: queue.Queue[tuple[int, object, VAEStreamState] | None] = queue.Queue()
        self._results: dict[int, tuple[object, BaseException | None]] = {}
        self._cond = threading.Condition()
        self._next_ticket = 1
        self._closed = False
        self._worker_stream = (
            torch.cuda.Stream(device=self.vae_device) if self.vae_device.type == "cuda" else None
        )
        self._thread = threading.Thread(target=self._worker_loop, name="nanolive-vae-stage", daemon=True)
        self._thread.start()

    def _decode_item(self, payload: object, vae_state: VAEStreamState) -> object:
        if isinstance(payload, ShmHandle):
            z = self.relay.get(payload, device=self.vae_device, unlink=True)
            rgb = self.vae.decode_chunk(z, vae_state)
            with self._cond:
                if self._closed:
                    return None
                return self.relay.put(rgb)
        z_t, ready_evt = payload  # type: ignore[misc]
        if self._worker_stream is not None:
            with torch.cuda.stream(self._worker_stream):
                if ready_evt is not None:
                    self._worker_stream.wait_event(ready_evt)
                if z_t.is_cuda and z_t.device != self.vae_device:
                    src_stream = torch.cuda.current_stream(z_t.device)
                    if ready_evt is not None:
                        src_stream.wait_event(ready_evt)
                    z_dst = z_t.to(device=self.vae_device, non_blocking=True)
                    z_t.record_stream(src_stream)
                elif z_t.is_cuda:
                    z_t.record_stream(self._worker_stream)
                    z_dst = z_t
                else:
                    z_dst = z_t.to(device=self.vae_device)
                rgb = self.vae.decode_chunk(z_dst, vae_state)
                done_evt = torch.cuda.Event()
                done_evt.record(self._worker_stream)
            return (rgb, done_evt)
        return self.vae.decode_chunk(z_t.to(device=self.vae_device), vae_state)

    def _worker_loop(self) -> None:
        while True:
            item = self._in_q.get()
            if item is None:
                return
            ticket, payload, vae_state = item
            try:
                with torch.inference_mode():
                    out = self._decode_item(payload, vae_state)
                err: BaseException | None = None
            except BaseException as exc:  # pragma: no cover
                out, err = None, exc
            with self._cond:
                if self._closed:
                    if isinstance(out, ShmHandle):
                        try:
                            self.relay.get(out, unlink=True)
                        except FileNotFoundError:
                            pass
                    return
                self._results[ticket] = (out, err)
                self._cond.notify_all()

    def submit(self, latent_chunk: torch.Tensor, vae_state: VAEStreamState) -> DecodeHandle:
        with self._cond:
            if self._closed:
                raise RuntimeError("Cannot submit to a closed DisaggregatedVAEPipeline")
            ticket = self._next_ticket
            self._next_ticket += 1
            if self.use_shm:
                payload: object = self.relay.put(latent_chunk)
            elif latent_chunk.is_cuda:
                z_copy = latent_chunk.detach().clone()
                evt = torch.cuda.Event()
                evt.record(torch.cuda.current_stream(z_copy.device))
                payload = (z_copy, evt)
            else:
                payload = (latent_chunk.detach().clone(), None)
            self._in_q.put((ticket, payload, vae_state))
        return DecodeHandle(ticket_id=ticket)

    def collect(self, handle: DecodeHandle) -> torch.Tensor:
        with self._cond:
            while handle.ticket_id not in self._results:
                if self._closed:
                    raise RuntimeError("DisaggregatedVAEPipeline closed while waiting in collect()")
                self._cond.wait()
            out, err = self._results.pop(handle.ticket_id)
        if err is not None:
            raise err
        if isinstance(out, ShmHandle):
            return self.relay.get(out, device=self.vae_device, unlink=True)
        if isinstance(out, tuple):
            rgb, done_evt = out
            consumer_stream = torch.cuda.current_stream(rgb.device)
            consumer_stream.wait_event(done_evt)
            rgb.record_stream(consumer_stream)
            return rgb
        assert isinstance(out, torch.Tensor)
        return out

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            # Drain pending input items BEFORE posting sentinel so sentinel is never discarded.
            while not self._in_q.empty():
                item = self._in_q.get_nowait()
                if item is not None and isinstance(item[1], ShmHandle):
                    try:
                        self.relay.get(item[1], unlink=True)
                    except FileNotFoundError:
                        pass
            for out, _ in self._results.values():
                if isinstance(out, ShmHandle):
                    try:
                        self.relay.get(out, unlink=True)
                    except FileNotFoundError:
                        pass
            self._results.clear()
            self._in_q.put(None)
            self._cond.notify_all()
        self._thread.join(timeout=5.0)
        self.relay.cleanup_all()
