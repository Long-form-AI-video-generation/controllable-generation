"""Generate matched standalone WAN videos with pose control off and on."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

from scripts.pose.bundle_io import file_hash


POSE_SHAPE = (3, 9, 128, 128)
LATENT_SHAPE = (1, 48, 3, 8, 8)
SAMPLER_SHIFT = 5.0


@torch.no_grad()
def sample_videos(
    model, scheduler_factory, pose, available, prompt, negative_prompt, *,
    strengths, steps, guidance, seed, device,
):
    """Return CPU videos and first-step velocity changes against pose-off."""
    device = torch.device(device)
    controls = {"pose_encoded": pose.unsqueeze(0).to(device)}
    mask = available.unsqueeze(0).to(device)
    videos = {}
    first_step_delta = {}
    baseline_prediction = None

    for strength in (0.0, *strengths):
        print(f"Sampling pose strength {strength:g}", flush=True)
        scheduler = scheduler_factory()
        scheduler.set_timesteps(steps, device=device, shift=SAMPLER_SHIFT)
        scheduler.set_begin_index(0)
        # Reset both the initial noise and any sampler RNG state per comparison.
        generator = torch.Generator(device=device).manual_seed(seed)
        latent = torch.randn(LATENT_SHAPE, generator=generator, device=device, dtype=torch.float32)
        model._control_strength = strength
        control_args = (
            {"control_features": controls, "pose_available": mask} if strength else {}
        )
        for index, timestep in enumerate(scheduler.timesteps):
            autocast = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if device.type == "cuda" else nullcontext()
            )
            with autocast:
                conditional = model(latent, timestep.reshape(1), [prompt], **control_args)
                unconditional = model(latent, timestep.reshape(1), [negative_prompt], **control_args)
            conditional = conditional.float()
            unconditional = unconditional.float()
            prediction = unconditional + guidance * (conditional - unconditional)
            if index == 0:
                if strength == 0.0:
                    baseline_prediction = prediction.clone()
                first_step_delta[strength] = float((prediction - baseline_prediction).abs().mean())
            latent = scheduler.step(
                prediction, timestep, latent, return_dict=False, generator=generator,
            )[0]
        video = model.decode_video(latent).squeeze(0).float().cpu()
        if tuple(video.shape) != POSE_SHAPE or not torch.isfinite(video).all():
            raise RuntimeError(f"invalid decoded video for pose strength {strength:g}")
        videos[strength] = video
    return videos, first_step_delta


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--filtered", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-checkpoint-steps", type=int,
                        help="Require a specific training step in the adapter checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--caption-cache", type=Path, required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--prompt", help="Override the clip's annotation caption")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strengths", nargs="+", type=float, default=[0.5, 1.0])
    return parser


def publish_outputs(output_dir, sample, videos, metadata, save_comparison):
    """Publish the directory only once the media and metadata have been written."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pose-inference-", dir=output_dir.parent) as staging:
        candidate = Path(staging)
        save_comparison(candidate, sample, videos)
        (candidate / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        # GNU mv preserves even an empty destination created by a competing run.
        subprocess.run(
            ["mv", "--no-clobber", "--no-target-directory", "--", str(candidate), str(output_dir)],
            check=True,
        )
        if candidate.exists():
            raise FileExistsError(f"output already exists: {output_dir}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.steps < 1 or not math.isfinite(args.guidance) or args.guidance < 0:
        parser.error("--steps must be positive and --guidance must be finite and nonnegative")
    if args.expected_checkpoint_steps is not None and args.expected_checkpoint_steps < 1:
        parser.error("--expected-checkpoint-steps must be positive")
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be a nonnegative 64-bit integer")
    if (
        any(not math.isfinite(value) or value <= 0 for value in args.strengths)
        or len(set(args.strengths)) != len(args.strengths)
    ):
        parser.error("--strengths must be distinct, finite and positive. Pose-off is always included.")
    if args.prompt is not None and not args.prompt.strip():
        parser.error("--prompt cannot be blank")
    if args.output_dir.exists() or args.output_dir.is_symlink():
        parser.error("--output-dir must be a new path")
    if args.caption_cache.resolve().is_relative_to(args.output_dir.resolve()):
        parser.error("--caption-cache must be outside --output-dir")
    if shutil.which("ffmpeg") is None:
        parser.error("ffmpeg is required to save the comparison videos")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("pose inference requires a CUDA GPU with bfloat16 support")
    device = torch.device("cuda:0")

    from .inference_media import REVIEW_FPS, save_comparison
    from .training_dataset import PoseTrainingDataset
    from .train import load_checkpoint

    dataset = PoseTrainingDataset(args.batch, args.filtered, split=args.split, video_id=args.video_id)
    if len(dataset) != 1:
        parser.error(f"expected one eligible clip for {args.video_id!r} in {args.split}, found {len(dataset)}")
    sample = dataset[0]
    pose = sample["controls"]["pose_encoded"]
    if tuple(pose.shape) != POSE_SHAPE:
        parser.error("this diagnostic requires nine 128×128 pose frames")
    prompt = args.prompt if args.prompt is not None else sample["caption"]
    checkpoint_hash = file_hash(args.checkpoint)

    # The wrapper locates the local Wan2.2 vendor checkout during import.
    from .wan_controllable import ControllableWAN
    from wan.configs import WAN_CONFIGS
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    from .caption_cache import prepare_captions

    wan_config = WAN_CONFIGS["ti2v-5B"]
    negative_prompt = wan_config.sample_neg_prompt
    captions = prepare_captions(
        [prompt, negative_prompt], args.model_dir, args.caption_cache, device,
        lambda stage, **details: print(stage, details, flush=True),
    )
    model = ControllableWAN(str(args.model_dir), device=str(device), caption_features=captions)
    model.eval().requires_grad_(False)
    if len(model.hooks) != len(model.control_injection_layers) or len(model.hooks) != 8:
        raise RuntimeError("expected all eight WAN pose hooks")
    checkpoint = load_checkpoint(model, args.checkpoint)
    if args.expected_checkpoint_steps is not None and checkpoint["steps"] != args.expected_checkpoint_steps:
        raise ValueError(
            f"expected adapter checkpoint from step {args.expected_checkpoint_steps}, "
            f"found step {checkpoint['steps']}"
        )
    base_identity = {
        "base_config_sha256": file_hash(args.model_dir / "config.json"),
        "base_weight_index_sha256": file_hash(
            args.model_dir / "diffusion_pytorch_model.safetensors.index.json"
        ),
    }
    for name, digest in base_identity.items():
        if checkpoint["run_metadata"].get(name) != digest:
            raise ValueError(f"base WAN identity differs from the adapter checkpoint: {name}")

    def scheduler_factory():
        return FlowUniPCMultistepScheduler(
            num_train_timesteps=wan_config.num_train_timesteps,
            shift=1,
            use_dynamic_shifting=False,
        )

    videos, first_step_delta = sample_videos(
        model, scheduler_factory, pose, sample["pose_available"], prompt, negative_prompt,
        strengths=args.strengths, steps=args.steps, guidance=args.guidance, seed=args.seed,
        device=device,
    )
    metadata = {
        "video_id": sample["video_id"],
        "shot_id": sample["shot_id"],
        "split": args.split,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "source_frame_indices": sample["pose_frame_indices"].tolist(),
        "pose_available": sample["pose_available"].tolist(),
        "pose_shape": list(POSE_SHAPE),
        "filtered_pose_sha256": file_hash(
            args.filtered / sample["video_id"] / sample["shot_id"] / "filtered.npz"
        ),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_steps": checkpoint["steps"],
        **base_identity,
        "control_metadata": model.checkpoint_metadata(),
        "sampler": "WAN FlowUniPC",
        "sampler_shift": SAMPLER_SHIFT,
        "sampling_steps": args.steps,
        "guidance": args.guidance,
        "seed": args.seed,
        "review_fps": REVIEW_FPS,
        "strengths": list(videos),
        "first_step_velocity_mae_vs_off": first_step_delta,
        "decoded_video_mae_vs_off": {
            strength: float((video - videos[0.0]).abs().mean())
            for strength, video in videos.items()
        },
    }
    publish_outputs(args.output_dir, sample, videos, metadata, save_comparison)
    print(f"Saved pose comparison in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
