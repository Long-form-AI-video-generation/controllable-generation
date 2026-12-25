"""Attach a trained pose expert to the DiT owned by native WAN inference."""

from collections import OrderedDict
from contextlib import contextmanager
import math

import torch
from torch import nn

from .control_adapter import (
    INJECTION_LAYERS,
    POSE_CONTROL_KEY,
    PoseControlAdapter,
    pose_checkpoint_metadata,
)
from .injection import CFG_CONTROL_POLICY, build_padded_control_residual


def _zero_projection(dim: int) -> nn.Module:
    projection = nn.Linear(dim, dim)
    nn.init.zeros_(projection.weight)
    nn.init.zeros_(projection.bias)
    # Match the proj.weight and proj.bias keys written by the pose trainer.
    return nn.Sequential(OrderedDict(proj=projection))


class PoseInferenceHooks(nn.Module):
    """Own only the pose modules, registered on WAN for one generation at a time."""

    control_ratio_cap = 0.1

    def __init__(self, dit_dim: int) -> None:
        super().__init__()
        self.control_adapter = PoseControlAdapter(dit_dim=dit_dim)
        self.zero_convs = nn.ModuleList(_zero_projection(dit_dim) for _ in INJECTION_LAYERS)
        self._prepared = None
        self._active = False

    def checkpoint_metadata(self) -> dict[str, object]:
        return pose_checkpoint_metadata(
            INJECTION_LAYERS, CFG_CONTROL_POLICY, self.control_ratio_cap,
        )

    @torch.no_grad()
    def prepare(self, pose: torch.Tensor, available: torch.Tensor) -> None:
        """Encode one aligned clip on the same device as the expert."""
        if self.training or self._active:
            raise RuntimeError("pose preparation requires an inactive eval-mode expert")
        self._prepared = None
        if pose.ndim != 4 or pose.shape[0] != 3 or pose.shape[-2:] != (128, 128):
            raise ValueError("expected a [3,T,128,128] pose tensor")
        if available.dtype != torch.bool or available.shape != (pose.shape[1],):
            raise ValueError("pose availability must contain one boolean per pose frame")
        if not available.any():
            raise ValueError("pose clip has no available frames")
        pose = pose.unsqueeze(0)
        self.control_adapter.condition_encoder._validate_input(pose)
        parameter = next(self.control_adapter.parameters())
        mask = available.to(parameter.device).unsqueeze(0).clone()
        pose = pose.to(parameter).masked_fill(~mask[:, None, :, None, None], 0)
        with torch.autocast(
            parameter.device.type, dtype=torch.bfloat16, enabled=parameter.is_cuda,
        ):
            tokens = self.control_adapter({POSE_CONTROL_KEY: pose})
        spatial = self.control_adapter.target_spatial
        self._prepared = tokens, mask, (pose.shape[2], spatial, spatial)

    @contextmanager
    def activate(self, wan: nn.Module, strength: float):
        """Apply the prepared pose to both native classifier-free guidance branches."""
        if self.training or self._prepared is None or self._active:
            raise RuntimeError("pose generation requires an inactive prepared eval-mode expert")
        if not math.isfinite(strength) or strength <= 0:
            raise ValueError("pose strength must be finite and positive")
        tokens, available, source_grid = self._prepared
        if tokens.device != next(self.zero_convs.parameters()).device:
            raise ValueError("prepare pose features after moving the expert to its inference device")
        if not hasattr(wan, "patch_embedding") or len(getattr(wan, "blocks", ())) <= INJECTION_LAYERS[-1]:
            raise ValueError("WAN must expose patch_embedding and all pose injection blocks")
        if getattr(getattr(wan, "config", None), "dim", None) != tokens.shape[-1]:
            raise ValueError("pose expert and WAN hidden dimensions differ")

        handles = []
        calls = [0] * len(INJECTION_LAYERS)
        grid = None

        def capture_grid(_module, _inputs, output):
            nonlocal grid
            if not isinstance(output, torch.Tensor) or output.ndim != 5:
                raise RuntimeError("WAN patch embedding must produce a [B,C,T,H,W] tensor")
            latest_grid = tuple(output.shape[2:])
            if grid is not None and grid != latest_grid:
                raise RuntimeError("WAN patch grid changed during pose generation")
            grid = latest_grid

        def injection_hook(index):
            def inject(_module, inputs):
                if grid is None:
                    raise RuntimeError("WAN patch grid was not captured")
                hidden = inputs[0]
                if hidden.device != tokens.device:
                    raise RuntimeError("pose expert must share the active WAN device")
                residual = build_padded_control_residual(
                    hidden,
                    tokens.expand(hidden.shape[0], -1, -1),
                    self.zero_convs[index],
                    source_grid=source_grid,
                    target_grid=grid,
                    ratio_cap=self.control_ratio_cap,
                    control_strength=strength,
                    pose_available=available.expand(hidden.shape[0], -1),
                )
                calls[index] += 1
                return (hidden + residual,) + inputs[1:]
            return inject

        self._active = True
        try:
            handles.append(wan.patch_embedding.register_forward_hook(capture_grid))
            for index, layer in enumerate(INJECTION_LAYERS):
                handles.append(wan.blocks[layer].register_forward_pre_hook(injection_hook(index)))
            yield
            if min(calls) == 0 or len(set(calls)) != 1:
                raise RuntimeError("WAN pose hooks did not fire equally at all injection layers")
        finally:
            for handle in handles:
                handle.remove()
            self._active = False
