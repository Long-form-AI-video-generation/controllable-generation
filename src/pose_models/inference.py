"""Generate matched pose-off and pose-guided videos with native WanTI2V."""

from __future__ import annotations

import argparse
from functools import partial
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch

from scripts.pose.bundle_io import file_hash


@torch.inference_mode()
def sample_videos(pipeline, expert, sample, prompt, image, *, strengths, settings):
    """Reuse the same WAN, initial image, noise and sampler for every strength."""
    pose = sample["controls"]["pose_encoded"]
    videos = {}
    first_step_delta = {}
    baseline_prediction = None

    def generate(strength):
        nonlocal baseline_prediction
        print(f"Sampling pose strength {strength:g}", flush=True)
        torch.manual_seed(settings["seed"])
        torch.cuda.manual_seed_all(settings["seed"])
        # WanTI2V calls the DiT with the positive then negative prompt at each
        # step. Observe only the first pair without changing the sampler.
        predictions = []

        def observe(_module, _inputs, output):
            if len(predictions) < 2:
                predictions.append(output[0].detach().float().cpu())

        with pipeline.model.register_forward_hook(observe):
            video = pipeline.generate(prompt, img=image, **settings)
        if len(predictions) != 2:
            raise RuntimeError("expected both WAN guidance branches at the first step")
        positive, negative = predictions
        guided = negative + settings["guide_scale"] * (positive - negative)
        if strength == 0:
            baseline_prediction = guided
        first_step_delta[strength] = float((guided - baseline_prediction).abs().mean())
        if (
            not isinstance(video, torch.Tensor) or video.ndim != 4
            or video.shape[:2] != (3, pose.shape[1])
            or (videos and video.shape != videos[0.0].shape)
            or not torch.isfinite(video).all()
        ):
            raise RuntimeError(f"invalid decoded video for pose strength {strength:g}")
        videos[strength] = video.float().cpu()

    # Native WAN runs the baseline with no expert hooks or weights on the GPU.
    generate(0.0)
    expert.to(pipeline.device)
    expert.prepare(pose, sample["pose_available"])
    for strength in strengths:
        with expert.activate(pipeline.model, strength):
            generate(strength)
    return videos, first_step_delta


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--batch", type=Path, help="Saved pose preprocessing batch")
    source.add_argument("--pose-npz", type=Path, help="External filtered.npz with source frame indices")
    parser.add_argument("--filtered", type=Path, help="Filtered replay directory for --batch")
    parser.add_argument("--video-id", help="One video in --batch")
    parser.add_argument("--split", choices=("train", "val"), help="Dataset split (default train)")
    parser.add_argument("--ref-video", type=Path, help="Original video for reviewing --pose-npz")
    conditioning = parser.add_mutually_exclusive_group(required=True)
    conditioning.add_argument("--ref-image", type=Path, help="Starting image for every WAN generation")
    conditioning.add_argument("--text-only", action="store_true", help="Run without a starting image")
    parser.add_argument("--prompt", help="Required for external poses, overrides the dataset caption")
    parser.add_argument("--model-dir", "--wan-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-checkpoint-steps", type=int,
                        help="Require a specific training step in the adapter checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size", help="WAN width*height for text-only or area budget for image guidance")
    parser.add_argument("--frame-num", type=int, help="Check the saved pose count (inferred by default)")
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strengths", "--control-strengths", nargs="+", type=float, default=[0.5, 1.0])
    parser.add_argument("--offload", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--t5-cpu", action="store_true",
                        help="Keep the text encoder on CPU (automatic with --no-offload)")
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
    if args.batch is not None:
        if args.filtered is None or not args.video_id or args.ref_video is not None:
            parser.error("--batch requires --filtered and --video-id and cannot use --ref-video")
        args.split = args.split or "train"
    else:
        if args.ref_video is None or not args.prompt:
            parser.error("--pose-npz requires --ref-video and --prompt")
        if any(value is not None for value in (args.filtered, args.video_id, args.split)):
            parser.error("--filtered, --video-id and --split apply only to --batch")
    if args.steps < 1 or not math.isfinite(args.guidance) or args.guidance < 0:
        parser.error("--steps must be positive and --guidance must be finite and nonnegative")
    if args.fps < 1:
        parser.error("--fps must be positive")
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
    if shutil.which("ffmpeg") is None:
        parser.error("ffmpeg is required to save the comparison videos")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("pose inference requires a CUDA GPU with bfloat16 support")

    from PIL import Image

    from .inference_hooks import PoseInferenceHooks
    from .inference_inputs import load_sample
    from .inference_media import save_comparison
    from .train import load_checkpoint

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Wan2.2"))
    import wan
    from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, WAN_CONFIGS

    config = WAN_CONFIGS["ti2v-5B"]
    if args.size is None:
        args.size = "832*480" if args.text_only else "480*832"
    if args.size not in SIZE_CONFIGS or args.size not in MAX_AREA_CONFIGS:
        parser.error(f"unknown WAN size {args.size!r}, choose from {', '.join(SIZE_CONFIGS)}")
    if args.text_only:
        # I2V rounds to the patch grid itself. T2V uses the supplied dimensions.
        width, height = SIZE_CONFIGS[args.size]
        dw = config.vae_stride[2] * config.patch_size[2]
        dh = config.vae_stride[1] * config.patch_size[1]
        if width % dw or height % dh:
            parser.error(f"text-only width and height must be multiples of {dw} and {dh}")
    sample, pose_path = load_sample(args)
    pose = sample["controls"]["pose_encoded"]
    if pose.shape[-2:] != (128, 128):
        parser.error("pose inference requires 128×128 pose maps")
    if args.frame_num is not None and args.frame_num != pose.shape[1]:
        parser.error(f"--frame-num must match the {pose.shape[1]} saved poses")
    prompt = args.prompt if args.prompt is not None else sample["caption"]
    image = None
    if args.ref_image:
        with Image.open(args.ref_image) as source:
            image = source.convert("RGB")

    expert = PoseInferenceHooks(config.dim).eval().requires_grad_(False)
    checkpoint_hash = file_hash(args.checkpoint)
    checkpoint = load_checkpoint(expert, args.checkpoint)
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

    settings = dict(
        size=SIZE_CONFIGS[args.size], max_area=MAX_AREA_CONFIGS[args.size],
        frame_num=pose.shape[1], sampling_steps=args.steps, guide_scale=args.guidance,
        seed=args.seed, offload_model=args.offload, sample_solver="unipc", shift=5.0,
    )
    # With offloading, WAN runs T5 on the GPU then moves it back before loading the DiT.
    t5_cpu = args.t5_cpu or not args.offload
    metadata = {
        "video_id": sample["video_id"],
        "shot_id": sample["shot_id"],
        "split": args.split or "external",
        "prompt": prompt,
        "negative_prompt": config.sample_neg_prompt,
        "pipeline": "WanTI2V",
        "mode": "i2v" if image is not None else "t2v",
        "ref_image_sha256": file_hash(args.ref_image) if image is not None else None,
        "ref_video_sha256": file_hash(args.ref_video) if args.ref_video else None,
        "source_frame_indices": sample["pose_frame_indices"].tolist(),
        "pose_available": sample["pose_available"].tolist(),
        "pose_shape": list(pose.shape),
        "filtered_pose_sha256": file_hash(pose_path),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_steps": checkpoint["steps"],
        **base_identity,
        "control_metadata": expert.checkpoint_metadata(),
        "sampler": "WAN FlowUniPC",
        "sampler_shift": settings["shift"],
        "sampling_steps": args.steps,
        "guidance": args.guidance,
        "seed": args.seed,
        "size": args.size,
        "offload": args.offload,
        "t5_cpu": t5_cpu,
        "review_fps": args.fps,
    }
    pipeline = wan.WanTI2V(
        config=config, checkpoint_dir=str(args.model_dir), device_id=0, rank=0,
        t5_cpu=t5_cpu, convert_model_dtype=True,
    )
    videos, first_step_delta = sample_videos(
        pipeline, expert, sample, prompt, image, strengths=args.strengths, settings=settings,
    )
    metadata.update(
        output_shape=list(videos[0.0].shape),
        strengths=list(videos),
        first_step_velocity_mae_vs_off=first_step_delta,
        decoded_video_mae_vs_off={
            strength: float((video - videos[0.0]).abs().mean())
            for strength, video in videos.items()
        },
    )
    publish_outputs(args.output_dir, sample, videos, metadata, partial(save_comparison, fps=args.fps))
    print(f"Saved pose comparison in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
