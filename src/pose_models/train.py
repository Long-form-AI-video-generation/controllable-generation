"""Train a WAN pose adapter from a saved extraction batch and its filtered replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from contextlib import nullcontext
from datetime import datetime, timezone
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from scripts.pose.bundle_io import exclusive_lock, file_hash


SCHEMA = "wan-pose-adapter-v1"
TRAINING_SCHEMA = "wan-pose-training-v1"
ORDER_POLICY = "epoch-permutation-v1"
OBJECTIVE = "linear-flow-matching-v1"
WEIGHT_DECAY = 0.0


def _log_event(device, stage, **details):
    """Flush stage boundaries even if the process dies during the next allocation."""
    event = {"time_utc": datetime.now(timezone.utc).isoformat(), "stage": stage, **details}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key = "rss_mib" if line.startswith("VmRSS:") else "peak_rss_mib"
                event[key] = int(line.split()[1]) / 1024
    except (OSError, ValueError, IndexError):
        pass  # Linux process accounting is optional.
    if device.type == "cuda" and torch.cuda.is_initialized():
        event.update(
            gpu_allocated_mib=torch.cuda.memory_allocated(device) / 2**20,
            gpu_reserved_mib=torch.cuda.memory_reserved(device) / 2**20,
            peak_gpu_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
        )
    print(json.dumps(event), flush=True)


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


def make_batch_loader(dataset, seed):
    """Build batches starting at a deterministic position in the shuffled dataset."""
    def load(start_step):
        size = len(dataset)
        if not size:
            return
        epoch, offset = divmod(start_step, size)
        while True:
            order_rng = torch.Generator().manual_seed((seed + epoch) % 2**64)
            order = torch.randperm(size, generator=order_rng).tolist()
            # DataLoader otherwise consumes the global RNG when creating an iterator.
            yield from DataLoader(dataset, batch_size=1, sampler=order[offset:],
                                  generator=torch.Generator().manual_seed(seed))
            epoch += 1
            offset = 0
    return load


def _cycle_batches(loader):
    while True:
        has_batch = False
        for batch in loader:
            has_batch = True
            yield batch
        if not has_batch:
            raise ValueError("no usable pose batches")


def train(
    model, loader, *, steps, device, learning_rate, seed, checkpoint_dir=None,
    save_every=25, resume=None, run_metadata=None,
) -> list[float]:
    """Train to a total step budget and return the losses computed in this call."""
    if type(steps) is not int or steps < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("steps must be a positive integer and learning rate must be positive")
    if checkpoint_dir is None and resume is not None:
        raise ValueError("resume requires a checkpoint directory")
    if checkpoint_dir is not None and (
        not callable(loader) or not isinstance(run_metadata, dict)
        or type(save_every) is not int or save_every < 1
    ):
        raise ValueError("checkpointing requires a step-indexed loader, metadata and a positive interval")
    device = torch.device(device)
    groups = model.get_trainable_parameter_groups()
    optimized = {id(param) for group in groups for param in group["params"]}
    pose_parameters = {
        id(param) for module in (model.control_adapter, model.zero_convs)
        for param in module.parameters()
    }
    if not optimized or optimized != pose_parameters:
        raise ValueError("optimizer must contain precisely the pose adapter and injection parameters")
    # Some WAN components are held in vendor wrappers outside model.parameters().
    for component in (model.wan, model.vae.model, getattr(model.text_encoder, "model", None)):
        if component is not None:
            component.requires_grad_(False)
    if {id(param) for param in model.parameters() if param.requires_grad} != optimized:
        raise ValueError("unexpected trainable parameter set")
    model.train()
    optimizer = torch.optim.AdamW(groups, lr=learning_rate, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator(device=device).manual_seed(seed)
    policy = {
        "target_steps": steps, "seed": seed, "learning_rate": learning_rate,
        "device_type": device.type, "order_policy": ORDER_POLICY,
        "objective": OBJECTIVE, "weight_decay": WEIGHT_DECAY,
    }
    directory = Path(checkpoint_dir) if checkpoint_dir is not None else None
    resume_path = Path(resume).resolve(strict=True) if resume is not None else None
    lock = exclusive_lock(directory / ".train.lock") if directory is not None else nullcontext()
    with lock:
        if directory is not None:
            _discard_interrupted_writes(directory)
        checkpoints = _step_checkpoints(directory) if directory is not None else []
        if checkpoints and checkpoints[-1][1].resolve() != resume_path:
            raise ValueError("resume from the latest checkpoint, or use a new checkpoint directory")
        completed = 0
        if resume_path is not None:
            _log_event(device, "resume_start", path=str(resume_path))
            completed = _load_training_checkpoint(
                model, optimizer, generator, resume_path, run_metadata, policy, device,
            )
            if checkpoints and completed != checkpoints[-1][0]:
                raise ValueError("checkpoint step differs from its filename")
            _prune_step_checkpoints(checkpoints)
            _log_event(device, "resume_complete", completed_steps=completed)
        batches = iter(loader(completed) if callable(loader) else _cycle_batches(loader))
        losses = []
        for update in range(completed + 1, steps + 1):
            _log_event(device, "batch_start", update=update)
            try:
                batch = next(batches)
            except StopIteration as error:
                raise ValueError("no usable pose batches") from error
            video_id = batch.get("video_id")
            if isinstance(video_id, (list, tuple)):
                video_id = video_id[0] if video_id else None
            _log_event(device, "update_start", update=update,
                       video_id=str(video_id) if video_id is not None else None)
            loss = training_step(model, batch, optimizer, device=device, generator=generator)
            losses.append(loss)
            _log_event(device, "update_complete", step=update, loss=loss)
            if directory is not None and (update % save_every == 0 or update == steps):
                checkpoint = directory / f"step-{update:08d}.pt"
                _log_event(device, "checkpoint_start", path=str(checkpoint))
                _save_training_checkpoint(
                    model, optimizer, generator, checkpoint, update, run_metadata, policy, device,
                )
                checkpoints.append((update, checkpoint))
                _prune_step_checkpoints(checkpoints)
                _log_event(device, "checkpoint_saved", path=str(checkpoint))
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


def _checkpoint_payload(model, steps, run_metadata, schema):
    if type(steps) is not int or steps < 1 or not isinstance(run_metadata, dict):
        raise ValueError("checkpoint requires positive integer steps and run metadata")
    run_metadata = json.loads(json.dumps(run_metadata, allow_nan=False))
    components = {"adapter": model.control_adapter, "zero_convs": model.zero_convs}
    payload = {
        "schema": schema,
        "control_metadata": model.checkpoint_metadata(),
        "run_metadata": run_metadata,
        "steps": steps,
        **{name: module.state_dict() for name, module in components.items()},
    }
    _check_checkpoint_weights(payload, components)
    return payload


def _publish_checkpoint(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".incomplete", delete=False,
    ) as f:
        temporary = Path(f.name)
        try:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _read_checkpoint(model, path, schema, expected_run_metadata):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != schema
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
    return payload, components


def _restore_weights(payload, components):
    for name, module in components.items():
        # Only load the validated tensors, dropping any serialized module metadata.
        module.load_state_dict(dict(payload[name]), strict=True)


def save_checkpoint(model, path, *, steps, run_metadata) -> None:
    """Publish adapter weights atomically under a new path."""
    _publish_checkpoint(_checkpoint_payload(model, steps, run_metadata, SCHEMA), path)


def load_checkpoint(model, path, *, expected_run_metadata=None) -> dict:
    """Load a compatible adapter checkpoint without changing frozen model weights."""
    payload, components = _read_checkpoint(model, path, SCHEMA, expected_run_metadata)
    _restore_weights(payload, components)
    return {"steps": payload["steps"], "run_metadata": payload["run_metadata"]}


def _step_checkpoints(directory):
    checkpoints = []
    for path in directory.glob("step-*.pt"):
        step = path.stem.removeprefix("step-")
        if (
            step.isascii() and step.isdecimal() and int(step) > 0
            and path.name == f"step-{int(step):08d}.pt"
        ):
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"invalid checkpoint path: {path}")
            checkpoints.append((int(step), path))
    return sorted(checkpoints)


def _prune_step_checkpoints(checkpoints):
    while len(checkpoints) > 2:
        checkpoints.pop(0)[1].unlink()


def _discard_interrupted_writes(directory):
    """Remove only trainer temp files left by a stopped writer under the run lock."""
    for path in directory.glob(".step-*.pt.*.incomplete"):
        if (
            re.fullmatch(r"\.step-[0-9]{8,}\.pt\.[a-z0-9_]{8}\.incomplete", path.name)
            and path.is_file() and not path.is_symlink()
        ):
            path.unlink()


def _check_optimizer_state(optimizer, saved, completed):
    current_groups = optimizer.state_dict()["param_groups"]
    if not isinstance(saved, dict) or saved.get("param_groups") != current_groups:
        raise ValueError("training checkpoint optimizer parameter groups differ")
    params = {
        key: param
        for group, state_group in zip(optimizer.param_groups, current_groups)
        for key, param in zip(state_group["params"], group["params"])
    }
    state = saved.get("state")
    if not isinstance(state, dict) or not state or not state.keys() <= params.keys():
        raise ValueError("invalid checkpoint optimizer state")
    for key, entry in state.items():
        if not isinstance(entry, dict) or entry.keys() != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError(f"invalid checkpoint optimizer entry: {key}")
        step = entry["step"]
        if not isinstance(step, torch.Tensor) or step.shape != () or not step.is_floating_point():
            raise ValueError(f"invalid checkpoint optimizer step: {key}")
        count = step.item()
        if not math.isfinite(count) or not count.is_integer() or not 1 <= count <= completed:
            raise ValueError(f"invalid checkpoint optimizer step: {key}")
        for name in ("exp_avg", "exp_avg_sq"):
            tensor = entry[name]
            param = params[key]
            if (
                not isinstance(tensor, torch.Tensor) or tensor.shape != param.shape
                or tensor.dtype != param.dtype or tensor.layout != param.layout
                or not tensor.isfinite().all()
                or (name == "exp_avg_sq" and (tensor < 0).any())
            ):
                raise ValueError(f"invalid checkpoint optimizer moment: {key}.{name}")


def _save_training_checkpoint(
    model, optimizer, generator, path, step, run_metadata, policy, device,
):
    payload = _checkpoint_payload(model, step, run_metadata, TRAINING_SCHEMA)
    optimizer_state = optimizer.state_dict()
    _check_optimizer_state(optimizer, optimizer_state, step)
    payload.update(
        policy=policy,
        optimizer=optimizer_state,
        noise_rng=generator.get_state(),
        cpu_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )
    _publish_checkpoint(payload, path)


def _load_training_checkpoint(model, optimizer, generator, path, run_metadata, policy, device):
    payload, components = _read_checkpoint(model, path, TRAINING_SCHEMA, run_metadata)
    if payload.get("policy") != policy or payload["steps"] > policy["target_steps"]:
        raise ValueError("training checkpoint policy or step count differs")
    _check_optimizer_state(optimizer, payload.get("optimizer"), payload["steps"])
    # Validate random states on independent generators before touching global RNGs.
    torch.Generator().set_state(payload["cpu_rng"])
    torch.Generator(device=device).set_state(payload["noise_rng"])
    if device.type == "cuda":
        torch.Generator(device=device).set_state(payload["cuda_rng"])
    optimizer.load_state_dict(payload["optimizer"])
    _restore_weights(payload, components)
    generator.set_state(payload["noise_rng"])
    torch.set_rng_state(payload["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(payload["cuda_rng"], device)
    return payload["steps"]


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
    parser.add_argument("--caption-cache", type=Path,
                        help="Precompute frozen T5 captions on the GPU and reuse this directory")
    parser.add_argument("--checkpoint-dir", type=Path, help="Dedicated directory for resumable training state")
    parser.add_argument("--save-every", type=int, default=25, help="Checkpoint interval in optimizer steps")
    parser.add_argument("--resume", type=Path, help="Explicit step checkpoint to continue from")
    args = parser.parse_args(argv)
    if args.steps < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("steps and learning rate must be positive")
    if args.save_every < 1:
        parser.error("--save-every must be positive")
    if args.resume is not None and args.checkpoint_dir is None:
        parser.error("--resume requires --checkpoint-dir")
    if args.checkpoint_dir is not None and args.output.parent.resolve() == args.checkpoint_dir.resolve():
        name = args.output.name
        if name == ".train.lock" or name.startswith(("step-", ".step-")):
            parser.error("--output uses a name reserved for the training checkpoint directory")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"output already exists: {args.output}")
    device = torch.device(args.device)
    log_stage = partial(_log_event, device)
    log_stage("startup")
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("pose training requires one visible CUDA GPU")
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            parser.error("pose training requires CUDA bfloat16 support")

    log_stage("dataset_start")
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
    log_stage("dataset_loaded", training_clips=counts)
    metadata = {
        **_input_identity(args.batch, args.filtered, args.model_dir),
        "objective": OBJECTIVE,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "weight_decay": WEIGHT_DECAY,
        "training_clips": counts,
    }

    from .wan_controllable import ControllableWAN

    caption_features = None
    if args.caption_cache is not None:
        from .caption_cache import prepare_captions

        caption_features = prepare_captions(
            dataset.captions, args.model_dir, args.caption_cache, device, log_stage,
        )

    log_stage("model_start")
    torch.manual_seed(args.seed)
    model = ControllableWAN(
        str(args.model_dir), device=str(device), vae_device=str(device), on_stage=log_stage,
        caption_features=caption_features,
    )
    log_stage("model_loaded")
    if args.checkpoint_dir is not None:
        loader = make_batch_loader(dataset, args.seed)
    else:
        loader = DataLoader(dataset, batch_size=1, shuffle=True,
                            generator=torch.Generator().manual_seed(args.seed))
    train(
        model, loader, steps=args.steps, device=device, learning_rate=args.learning_rate,
        seed=args.seed, checkpoint_dir=args.checkpoint_dir, save_every=args.save_every,
        resume=args.resume, run_metadata=metadata,
    )
    log_stage("export_start")
    save_checkpoint(model, args.output, steps=args.steps, run_metadata=metadata)
    load_checkpoint(model, args.output, expected_run_metadata=metadata)
    log_stage("export_verified", path=str(args.output))
    print(f"Saved and reloaded {args.output}", flush=True)


if __name__ == "__main__":
    main()
