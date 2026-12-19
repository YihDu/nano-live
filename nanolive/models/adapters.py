"""Pluggable interactive world-model ConditionAdapter with Step-0 zero perturbation."""

from __future__ import annotations

import torch
import torch.nn as nn

from nanolive.engine.kv_cache import StreamStatePool


def _add_frame_cond(tokens: torch.Tensor, emb: torch.Tensor, num_frames: int) -> torch.Tensor:
    """Broadcast ``[B, D]``, ``[B, 1, D]``, ``[B, F, D]``, or per-chunk ``[B, C, D]`` onto ``[B, F*S, D]``."""
    if emb.ndim == 2:
        return tokens + emb.unsqueeze(1)
    if emb.ndim != 3:
        raise ValueError(f"Expected 2D/3D projected condition tensor, got shape {tuple(emb.shape)}")
    f_c = emb.shape[1]
    if f_c == 1:
        return tokens + emb
    if f_c != num_frames:
        if num_frames % f_c == 0:
            emb = emb.repeat(1, num_frames // f_c, 1)
        else:
            raise ValueError(f"Condition frames ({f_c}) incompatible with active frames ({num_frames})")
    b, seq_len, d = tokens.shape
    return (tokens.view(b, num_frames, seq_len // num_frames, d) + emb.unsqueeze(2)).reshape(b, seq_len, d)


class ActionConditionAdapter(nn.Module):
    """Reference zero-initialized camera/action adapter for interactive world models."""

    BANK_KEY = "action_history"

    def __init__(
        self,
        model_dim: int,
        action_dim: int = 8,
        camera_dim: int = 12,
        target_layers: tuple[int, ...] = (0,),
    ) -> None:
        super().__init__()
        self.target_layers = frozenset(target_layers)
        self.action_proj = nn.Sequential(nn.Linear(action_dim, model_dim), nn.SiLU(), nn.Linear(model_dim, model_dim))
        self.camera_proj = nn.Sequential(nn.Linear(camera_dim, model_dim), nn.SiLU(), nn.Linear(model_dim, model_dim))
        nn.init.zeros_(self.action_proj[-1].weight)
        nn.init.zeros_(self.action_proj[-1].bias)
        nn.init.zeros_(self.camera_proj[-1].weight)
        nn.init.zeros_(self.camera_proj[-1].bias)

    def on_post_patchify(
        self,
        x: torch.Tensor,
        camera_pose: torch.Tensor | None,
        action: torch.Tensor | None,
        num_frames: int = 1,
    ) -> torch.Tensor:
        out = x
        if action is not None:
            out = _add_frame_cond(out, self.action_proj(action.to(device=x.device, dtype=x.dtype)), num_frames)
        if camera_pose is not None:
            out = _add_frame_cond(out, self.camera_proj(camera_pose.to(device=x.device, dtype=x.dtype)), num_frames)
        return out

    def on_block_post(
        self,
        layer_idx: int,
        x: torch.Tensor,
        state_pool: StreamStatePool | None,
        camera_pose: torch.Tensor | None,
        action: torch.Tensor | None,
    ) -> torch.Tensor:
        if state_pool is not None and layer_idx in self.target_layers and action is not None:
            prev = state_pool.extra_banks.get(self.BANK_KEY)
            if isinstance(prev, torch.Tensor) and prev.shape == action.shape and prev.device == action.device:
                prev.copy_(action.detach(), non_blocking=True)
            else:
                state_pool.extra_banks[self.BANK_KEY] = action.detach().clone()
        return x
