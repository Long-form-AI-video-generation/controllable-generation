"""WAN wrapper for pose-conditioned video generation."""

from __future__ import annotations

from collections.abc import Callable
import json

import torch
import torch.nn.functional as F

from src.depth_models.wan_controllable import ControllableWAN as DepthControllableWAN

from .control_adapter import PoseControlAdapter
from .training_inputs import prepare_pose_video
from src.pose_models.injection import (
    CFG_CONTROL_POLICY,
    build_padded_control_residual,
    validate_cfg_control_policy,
)


class ControllableWAN(DepthControllableWAN):
    """WAN 2.2 with a checkpointed pose condition path."""

    _pose_available: torch.Tensor | None = None
    _on_stage: Callable[[str], None] | None = None
    _caption_features: dict[str, torch.Tensor] | None = None

    def __init__(
        self,
        checkpoint_dir: str,
        device: str = "cuda",
        control_injection_layers: tuple[int, ...] = (0, 4, 8, 12, 16, 20, 24, 28),
        *,
        vae_device: str | None = None,
        cfg_control_policy: str = CFG_CONTROL_POLICY,
        control_ratio_cap: float = 0.1,
        on_stage: Callable[[str], None] | None = None,
        caption_features: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self._on_stage = on_stage
        self._caption_features = caption_features
        self.vae_device = torch.device(vae_device or device)
        # The inherited cached-text path uses this name separately from device.
        self.dit_device = torch.device(device)
        self.cfg_control_policy = validate_cfg_control_policy(cfg_control_policy)
        self.control_ratio_cap = float(control_ratio_cap)
        if self.control_ratio_cap < 0.0:
            raise ValueError("control_ratio_cap must be non-negative")

        super().__init__(
            checkpoint_dir=checkpoint_dir,
            device=device,
            control_injection_layers=list(control_injection_layers),
        )

        dit_dim = self.wan.config.dim
        self.control_adapter = PoseControlAdapter(
            hidden_dim=512,
            dit_dim=dit_dim,
            condition_dim=256,
            target_spatial=16,
            use_gradient_checkpointing=False,
        ).to(device)
        self._control_strength = 1.0
        self._stage("adapter_loaded")
        self._on_stage = None

    def _stage(self, name: str) -> None:
        if self._on_stage is not None:
            self._on_stage(name)

    def _load_wan(self):
        """Keep only one checkpoint shard on the host and move WAN before T5."""
        from safetensors.torch import load_file

        self._stage("wan_start")
        # Keep vendor initialization (including non-buffer rotary frequencies)
        # and the same random draw order as the original CPU constructor.
        wan = self._build_wan().to(device=self.device, dtype=torch.bfloat16)
        self._stage("wan_initialized")
        index = self.checkpoint_dir / "diffusion_pytorch_model.safetensors.index.json"
        weight_map = json.loads(index.read_text())["weight_map"]
        expected = set(wan.state_dict())
        if set(weight_map) != expected:
            raise ValueError("WAN checkpoint index keys differ from model weights")
        for filename in sorted(set(weight_map.values())):
            print(f"     Loading {filename}...", flush=True)
            shard = load_file(str(self.checkpoint_dir / filename), device="cpu")
            if set(shard) != {key for key, path in weight_map.items() if path == filename}:
                raise ValueError(f"WAN shard keys differ from index for {filename}")
            # Missing keys belong to other shards. PyTorch still checks tensor shapes.
            wan.load_state_dict(shard, strict=False)
            del shard
        self._stage("wan_loaded")
        return wan.requires_grad_(False).eval()

    def _load_text_encoder(self):
        if self._caption_features is not None:
            self._stage("t5_using_cache")
            self._stage("adapter_start")
            return None, None
        self._stage("t5_start")
        encoder = super()._load_text_encoder()
        self._stage("t5_loaded")
        self._stage("adapter_start")
        return encoder

    def _load_vae(self):
        """Place the frozen TI2V VAE on the explicitly selected device."""
        self._stage("vae_start")
        from wan.modules.vae2_2 import Wan2_2_VAE

        vae_path = self.checkpoint_dir / "Wan2.2_VAE.pth"
        if not vae_path.is_file():
            raise FileNotFoundError(f"VAE not found at {vae_path}")
        vae = Wan2_2_VAE(
            vae_pth=str(vae_path), z_dim=48, c_dim=160,
            dim_mult=[1, 2, 4, 4], temperal_downsample=[False, True, True],
            dtype=torch.float16 if self.vae_device.type == "cuda" else torch.float32,
            device=self.vae_device,
        )
        vae.model.requires_grad_(False).eval()
        self._stage("vae_loaded")
        return vae

    def encode_video(
        self,
        video: torch.Tensor,
        *,
        pose: torch.Tensor,
        video_frame_indices: torch.Tensor,
        pose_frame_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Validate paired loader inputs and normalize RGB exactly once for the VAE.

        Source indices are required: shape agreement alone cannot establish that
        independently sampled video and controls refer to the same frames.
        """
        normalized = prepare_pose_video(
            video,
            pose,
            video_frame_indices=video_frame_indices,
            pose_frame_indices=pose_frame_indices,
        )
        normalized = normalized.to(self.vae_device)
        with torch.no_grad():
            latents = self.vae.encode(list(normalized.unbind(0)))
            latent = torch.stack(latents)
        return latent.to(self.device)

    def decode_video(self, latent: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            videos = self.vae.decode(list(latent.to(self.vae_device).unbind(0)))
            video = torch.stack(videos)
        return video.to(self.device)

    def encode_text(self, prompts: list) -> list:
        """Apply the same WAN padding to cached and freshly encoded captions."""
        if self._caption_features is not None:
            embeddings = [self._caption_features[prompt] for prompt in prompts]
        else:
            with torch.no_grad():
                embeddings = self.text_encoder(prompts, device=self.t5_device)
        return [
            F.pad(embedding, (0, 0, 0, max(0, 512 - embedding.shape[0])))
            .to(self.device, dtype=torch.float32)
            for embedding in embeddings
        ]

    def forward(self, latent, timesteps, prompts, control_features=None, *, pose_available=None):
        """Run WAN with an optional per-frame boolean pose-availability tensor."""
        self._control_signal = None
        self._current_wan_grid = None
        self._pose_available = None
        if pose_available is not None and control_features is None:
            raise ValueError("pose availability requires pose_encoded controls")
        if control_features is not None:
            if set(control_features) != {"pose_encoded"}:
                raise ValueError("expected only pose_encoded controls")
            pose = control_features["pose_encoded"]
            self.control_adapter.condition_encoder._validate_input(pose)
            expected = (pose.shape[0], 48, 1 + (pose.shape[2] - 1) // 4,
                        pose.shape[3] // 16, pose.shape[4] // 16)
            if pose.shape[3] % 32 or pose.shape[4] % 32:
                raise ValueError("pose spatial dimensions must be multiples of 32")
            if tuple(latent.shape) != expected:
                raise ValueError(f"expected WAN latent {expected}, got {tuple(latent.shape)}")
            parameter = next(self.control_adapter.parameters())
            pose = pose.to(device=parameter.device, dtype=parameter.dtype)
            if pose_available is not None:
                if (not isinstance(pose_available, torch.Tensor)
                        or pose_available.dtype != torch.bool
                        or pose_available.shape != (pose.shape[0], pose.shape[2])):
                    raise ValueError("pose availability must be a boolean [B,T] tensor")
                pose_available = pose_available.to(device=pose.device)
                pose = pose.masked_fill(~pose_available[:, None, :, None, None], 0)
            control_features = {"pose_encoded": pose}
        self._pose_available = pose_available
        try:
            return super().forward(latent, timesteps, prompts, control_features)
        finally:
            self._control_signal = None
            self._pose_available = None

    def train(self, mode: bool = True):
        """Train pose modules while keeping every pretrained component in eval."""
        super().train(mode)
        for frozen_component in (
            self.wan,
            getattr(self.vae, "model", None),
            getattr(self.text_encoder, "model", None),
        ):
            if frozen_component is not None:
                frozen_component.eval()
        self.control_adapter.train(mode)
        self.zero_convs.train(mode)
        return self

    def _control_injection_hook(self, module, inputs):
        if self._control_signal is None:
            return inputs
        if self._current_wan_grid is None:
            raise RuntimeError("WAN patch grid was not captured")

        hidden_states = inputs[0]
        hook_index = self._block_to_hook_idx[id(module)]
        source_tokens = self._control_signal
        if source_tokens.shape[1] % (16 * 16) != 0:
            raise RuntimeError(
                f"invalid pose token count: {source_tokens.shape[1]}"
            )
        source_grid = (source_tokens.shape[1] // (16 * 16), 16, 16)
        residual = build_padded_control_residual(
            hidden_states,
            source_tokens,
            self.zero_convs[hook_index],
            source_grid=source_grid,
            target_grid=self._current_wan_grid,
            ratio_cap=self.control_ratio_cap,
            control_strength=float(self._control_strength),
            pose_available=self._pose_available,
        )
        return (hidden_states + residual,) + inputs[1:]

    def get_trainable_parameter_groups(self) -> list[dict]:
        gate_params = [self.control_adapter.modality_gate]
        adapter_params = [
            parameter
            for name, parameter in self.control_adapter.named_parameters()
            if name != "modality_gate"
        ]
        return [
            {"params": adapter_params, "name": "control_adapter"},
            {"params": list(self.zero_convs.parameters()), "name": "zero_convs"},
            {"params": gate_params, "name": "modality_gates"},
        ]

    def checkpoint_metadata(self) -> dict[str, object]:
        return {
            "control_type": "pose",
            "control_key": "pose_encoded",
            "input_channels": 3,
            "condition_encoder": "PoseConditionEncoder",
            "condition_dim": 256,
            "target_spatial": 16,
            "injection_layers": list(self.control_injection_layers),
            "cfg_control_policy": self.cfg_control_policy,
            "control_ratio_cap": self.control_ratio_cap,
            "frame_count_rule": "4n+1",
            "video_input_range": [0.0, 1.0],
            "vae_input_range": [-1.0, 1.0],
            "pose_input_range": [0.0, 1.0],
        }
