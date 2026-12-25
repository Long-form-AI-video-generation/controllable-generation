"""Export aligned source, pose maps and generated video frames for review."""

from collections.abc import Iterable
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch


REVIEW_FPS = 16
SHEET_MAX_FRAMES = 9


def _rgb(frame: torch.Tensor, *, generated: bool = False) -> np.ndarray:
    if not torch.isfinite(frame).all():
        raise ValueError("cannot export nonfinite frames")
    value = frame.detach().float()
    if generated:
        value = (value + 1) / 2
    pixels = value.clamp(0, 1).mul(255).round().byte()
    return pixels.permute(1, 2, 0).contiguous().cpu().numpy()


def _write_video(
    path: Path, frames: Iterable[np.ndarray], *, height: int, width: int, fps: int
) -> None:
    command = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-n",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            with process.stdin as stream:
                for frame in frames:
                    stream.write(memoryview(frame))
        except BrokenPipeError:
            status = process.wait()
            if status == 0:
                raise
        status = process.wait()
        if status != 0:
            raise subprocess.CalledProcessError(status, command)


def save_comparison(
    output_dir: Path, sample: dict, videos: dict[float, torch.Tensor], *,
    fps: int = REVIEW_FPS,
) -> None:
    """Save full videos and sample up to nine rows for the comparison sheet."""
    source = sample["video"]
    pose = sample["controls"]["pose_encoded"]
    indices = sample["video_frame_indices"].tolist()
    available = sample["pose_available"].tolist()
    count = len(indices)
    if not count or fps <= 0 or count != len(available):
        raise ValueError("comparison requires positive FPS and matching frame indices and flags")
    if source.shape != pose.shape or source.shape[:2] != (3, count) or source.ndim != 4:
        raise ValueError("source and pose maps must share [3,T,H,W]")
    if 0.0 not in videos:
        raise ValueError("comparison requires a pose-off baseline")

    output_shape = videos[0.0].shape
    if len(output_shape) != 4 or output_shape[:2] != (3, count) or any(
        v.shape != output_shape for v in videos.values()
    ):
        raise ValueError("generated videos must share [3,T,H,W] with the reference frame count")

    height, width = output_shape[-2:]
    for strength, video in videos.items():
        name = f"pose_{strength}" if strength else "baseline"
        _write_video(
            output_dir / f"{name}.mp4",
            (_rgb(video[:, i], generated=True) for i in range(count)),
            height=height, width=width, fps=fps,
        )

    total_width = width * (2 + len(videos))
    header_height = 26
    sampled = set(np.linspace(0, count - 1, min(count, SHEET_MAX_FRAMES), dtype=int))
    sheet_rows = []

    def comparison_frames():
        for i, index in enumerate(indices):
            row = np.full((header_height + height, total_width, 3), (19, 24, 32), np.uint8)
            panels = (
                ("Reference", cv2.resize(_rgb(source[:, i]), (width, height))),
                ("Pose map" if available[i] else "No pose",
                 cv2.resize(_rgb(pose[:, i]), (width, height))),
                *((f"Pose {s}" if s else "Pose off", _rgb(v[:, i], generated=True))
                  for s, v in videos.items()),
            )
            for j, (label, frame) in enumerate(panels):
                start = j * width
                row[header_height:, start:start + width] = frame
                if j == 0:
                    label = f"Frame {index}"
                cv2.putText(
                    row, label, (start + 7, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (240, 244, 250), 1, cv2.LINE_AA,
                )
            if i in sampled:
                sheet_rows.append(cv2.cvtColor(row, cv2.COLOR_RGB2BGR))
            yield row

    _write_video(
        output_dir / "comparison.mp4", comparison_frames(),
        height=header_height + height, width=total_width, fps=fps,
    )
    if not cv2.imwrite(str(output_dir / "comparison.png"), np.vstack(sheet_rows)):
        raise OSError("could not write comparison.png")
