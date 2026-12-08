"""Trainable encoder for head/torso/limb Gaussian pose maps."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _group_count(channels: int) -> int:
    return next(
        groups for groups in range(min(8, channels), 0, -1)
        if channels % groups == 0
    )


class ConvBlock3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: tuple[int, int, int] = (1, 3, 3),
        stride: tuple[int, int, int] = (1, 1, 1),
        padding: tuple[int, int, int] = (0, 1, 1),
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TemporalRefinement(nn.Module):
    """Refine time independently at every spatial position."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv3d(
            channels,
            channels,
            kernel_size=(3, 1, 1),
            padding=(1, 0, 0),
            groups=channels,
            bias=False,
        )
        self.pointwise = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.depthwise(x)
        x = self.pointwise(x)
        return self.activation(self.norm(x) + residual)


class PoseConditionEncoder(nn.Module):
    """Map ``[B,3,T,H,W]`` pose controls to ``[B,256,T,16,16]``."""

    def __init__(
        self,
        *,
        out_channels: int = 256,
        target_spatial: int = 16,
        use_gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if out_channels <= 0:
            raise ValueError("out_channels must be positive")
        if target_spatial <= 0:
            raise ValueError("target_spatial must be positive")

        self.out_channels = out_channels
        self.target_spatial = target_spatial
        self.use_gradient_checkpointing = use_gradient_checkpointing

        self.stem = ConvBlock3d(3, 32)
        self.downsample = nn.Sequential(
            ConvBlock3d(32, 64, stride=(1, 2, 2)),
            ConvBlock3d(64, 128, stride=(1, 2, 2)),
            ConvBlock3d(128, out_channels, stride=(1, 2, 2)),
        )
        self.temporal = TemporalRefinement(out_channels)
        self.output_projection = nn.Conv3d(out_channels, out_channels, kernel_size=1)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def _validate_input(control: torch.Tensor) -> None:
        if control.ndim != 5:
            raise ValueError(
                f"expected pose control [B,3,T,H,W], got {tuple(control.shape)}"
            )
        if control.shape[1] != 3:
            raise ValueError(
                f"expected three pose channels, got {control.shape[1]}"
            )
        if not control.is_floating_point():
            raise ValueError("pose controls must be floating point Gaussian maps")
        if control.shape[0] <= 0:
            raise ValueError("pose batch must be non-empty")
        if control.shape[2] <= 0 or control.shape[3] <= 0 or control.shape[4] <= 0:
            raise ValueError("pose control dimensions must be non-empty")
        if (control.shape[2] - 1) % 4:
            raise ValueError("pose frame count must be 4n+1; resample video and pose together")
        if not torch.isfinite(control).all():
            raise ValueError("pose control contains NaN or Inf")
        minimum = float(control.detach().amin())
        maximum = float(control.detach().amax())
        if minimum < 0.0 or maximum > 1.0:
            raise ValueError(
                f"pose control must be in [0,1], got [{minimum}, {maximum}]"
            )

    def _encode(self, control: torch.Tensor) -> torch.Tensor:
        x = self.stem(control)
        x = self.downsample(x)
        if x.shape[-2:] != (self.target_spatial, self.target_spatial):
            x = F.interpolate(
                x,
                size=(x.shape[2], self.target_spatial, self.target_spatial),
                mode="trilinear",
                align_corners=False,
            )
        x = self.temporal(x)
        return self.output_projection(x)

    def forward(self, control: torch.Tensor) -> torch.Tensor:
        self._validate_input(control)
        if self.use_gradient_checkpointing and self.training:
            return checkpoint(
                self._encode,
                control,
                use_reentrant=False,
            )
        return self._encode(control)
