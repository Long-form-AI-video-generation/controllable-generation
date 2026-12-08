"""Train a WAN pose adapter from a saved extraction batch and its filtered replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from scripts.pose.bundle_io import file_hash


SCHEMA = "wan-pose-adapter-v1"
OBJECTIVE = "linear-flow-matching-v1"
WEIGHT_DECAY = 0.0


def training_step(model, batch, optimizer, *, device, generator=None) -> float:
    """Update the pose parameters once using the entire video as the target."""
    device = torch.device(device)
    pose = batch["controls"]["pose_encoded"]
    available = batch["pose_available"]
    if available.dtype != torch.bool or available.shape != (pose.shape[0], pose.shape[2]):
        raise ValueError("pose_available must be boolean [B,T]")
    if not available.any(dim=1).all():
        raise ValueError("each training clip must have at least one available pose frame")
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        latent = model.encode_video(
            batch["video"],
            pose=pose,
            video_frame_indices=batch["video_frame_indices"],
            pose_frame_indices=batch["pose_frame_indices"],
        ).float()
        timesteps = torch.randint(50, 950, (latent.shape[0],), device=device, generator=generator)
        noise = torch.randn(latent.shape, device=device, dtype=torch.float32, generator=generator)
        fraction = (timesteps.float() / 1000).view(-1, 1, 1, 1, 1)
        noisy = latent.lerp(noise, fraction)
        target = noise - latent
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        prediction = model(noisy, timesteps, list(batch["caption"]),
                           {"pose_encoded": pose}, pose_available=available)
    if prediction.shape != target.shape:
        raise ValueError("WAN prediction and flow target shapes differ")
    loss = F.mse_loss(prediction.float(), target)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite training loss")
    loss.backward()
    gradients = [
        param.grad for group in optimizer.param_groups for param in group["params"]
        if param.grad is not None
    ]
    if not gradients or not torch.stack([grad.isfinite().all() for grad in gradients]).all():
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("training gradients are missing or nonfinite")
    optimizer.step()
    return float(loss.detach())


def train(model, loader, *, steps, device, learning_rate, seed) -> list[float]:
    """Train for a fixed number of optimizer steps, cycling over the loader."""
    if type(steps) is not int or steps < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("steps must be a positive integer and learning rate must be positive")
    groups = model.get_trainable_parameter_groups()
    optimized = {id(param) for group in groups for param in group["params"]}
    pose_parameters = {
        id(param) for module in (model.control_adapter, model.zero_convs)
        for param in module.parameters()
    }
    if not optimized or optimized != pose_parameters:
        raise ValueError("optimizer must contain precisely the pose adapter and injection parameters")
    # Some WAN components are held in vendor wrappers outside model.parameters().
    for component in (model.wan, model.vae.model, model.text_encoder.model):
        component.requires_grad_(False)
    if {id(param) for param in model.parameters() if param.requires_grad} != optimized:
        raise ValueError("unexpected trainable parameter set")
    model.train()
    optimizer = torch.optim.AdamW(groups, lr=learning_rate, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator(device=device).manual_seed(seed)
    losses = []
    while len(losses) < steps:
        initial_count = len(losses)
        for batch in loader:
            loss = training_step(model, batch, optimizer, device=device, generator=generator)
            losses.append(loss)
            print(json.dumps({"step": len(losses), "loss": loss}), flush=True)
            if len(losses) == steps:
                break
        if len(losses) == initial_count:
            raise ValueError("no usable pose batches")
    return losses


def _check_checkpoint_weights(payload, components) -> None:
    for name, module in components.items():
        expected = module.state_dict()
        saved = payload.get(name)
        if not isinstance(saved, dict) or saved.keys() != expected.keys():
            raise ValueError(f"checkpoint {name} keys differ")
        for key, tensor in saved.items():
            reference = expected[key]
            if (
                not isinstance(tensor, torch.Tensor) or tensor.shape != reference.shape
                or tensor.dtype != reference.dtype or tensor.layout != reference.layout
                or not tensor.isfinite().all()
            ):
                raise ValueError(f"invalid checkpoint tensor: {name}.{key}")


def save_checkpoint(model, path, *, steps, run_metadata) -> None:
    """Publish adapter weights atomically under a new path."""
    if type(steps) is not int or steps < 1 or not isinstance(run_metadata, dict):
        raise ValueError("checkpoint requires positive integer steps and run metadata")
    # Restrict run metadata to data supported by the weights-only loader.
    run_metadata = json.loads(json.dumps(run_metadata, allow_nan=False))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    components = {"adapter": model.control_adapter, "zero_convs": model.zero_convs}
    payload = {
        "schema": SCHEMA,
        "control_metadata": model.checkpoint_metadata(),
        "run_metadata": run_metadata,
        "steps": steps,
        **{name: module.state_dict() for name, module in components.items()},
    }
    _check_checkpoint_weights(payload, components)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        temporary = Path(f.name)
        try:
            torch.save(payload, f)
            f.flush()
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_checkpoint(model, path, *, expected_run_metadata=None) -> dict:
    """Load a compatible adapter checkpoint without changing frozen model weights."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != SCHEMA
        or payload.get("control_metadata") != model.checkpoint_metadata()
        or type(payload.get("steps")) is not int
        or payload["steps"] < 1
        or not isinstance(payload.get("run_metadata"), dict)
    ):
        raise ValueError("incompatible pose adapter checkpoint")
    if expected_run_metadata is not None and payload["run_metadata"] != expected_run_metadata:
        raise ValueError("checkpoint run metadata differs")
    components = {"adapter": model.control_adapter, "zero_convs": model.zero_convs}
    # Preflight both components so invalid weights cannot partially update the model.
    _check_checkpoint_weights(payload, components)
    for name, module in components.items():
        # Only load the validated tensors, dropping any serialized module metadata.
        module.load_state_dict(dict(payload[name]), strict=True)
    return {"steps": payload["steps"], "run_metadata": payload["run_metadata"]}


def _input_identity(batch_root, filtered_root, model_dir):
    batch_path = batch_root / "batch.json"
    config = json.loads(batch_path.read_text())["config"]
    train_ids = set(map(str, json.loads(Path(config["split_manifest"]).read_text())["train"]))
    manifests = {}
    for shot in config["shots"]:
        if shot["video_id"] in train_ids:
            relative = Path(shot["video_id"]) / shot["shot_id"] / "manifest.json"
            manifests[relative.as_posix()] = file_hash(filtered_root / relative)
    return {
        "batch_sha256": file_hash(batch_path),
        "filtered_manifests_sha256": hashlib.sha256(
            json.dumps(manifests, sort_keys=True).encode()
        ).hexdigest(),
        "base_model_dir": str(model_dir.resolve()),
        "base_config_sha256": file_hash(model_dir / "config.json"),
        "base_weight_index_sha256": file_hash(model_dir / "diffusion_pytorch_model.safetensors.index.json"),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path, help="Saved extraction batch directory")
    parser.add_argument("--filtered", required=True, type=Path, help="Checksummed filtered replay directory")
    parser.add_argument("--model-dir", required=True, type=Path, help="WAN 2.2 TI2V-5B checkpoint directory")
    parser.add_argument("--output", required=True, type=Path, help="New adapter checkpoint file")
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--learning-rate", default=1e-4, type=float)
    parser.add_argument("--seed", default=41, type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.steps < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("steps and learning rate must be positive")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"output already exists: {args.output}")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("pose training requires one visible CUDA GPU")
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            parser.error("pose training requires CUDA bfloat16 support")

    from .training_dataset import PoseTrainingDataset

    dataset = PoseTrainingDataset(args.batch, args.filtered, split="train")
    if not len(dataset):
        raise ValueError("no usable pose clips in the frozen training split")
    counts = {
        "complete": dataset.complete_count,
        "partial": dataset.partial_count,
        "skipped_empty": len(dataset.skipped_empty),
        "skipped_short": len(dataset.skipped_short),
    }
    print(json.dumps({"training_clips": counts}), flush=True)
    metadata = {
        **_input_identity(args.batch, args.filtered, args.model_dir),
        "objective": OBJECTIVE,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "weight_decay": WEIGHT_DECAY,
        "training_clips": counts,
    }

    from .wan_controllable import ControllableWAN

    torch.manual_seed(args.seed)
    model = ControllableWAN(str(args.model_dir), device=str(device), vae_device=str(device))
    loader = DataLoader(dataset, batch_size=1, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    losses = train(model, loader, steps=args.steps, device=device,
                   learning_rate=args.learning_rate, seed=args.seed)
    save_checkpoint(model, args.output, steps=len(losses), run_metadata=metadata)
    load_checkpoint(model, args.output, expected_run_metadata=metadata)
    print(f"Saved and reloaded {args.output}", flush=True)


if __name__ == "__main__":
    main()
