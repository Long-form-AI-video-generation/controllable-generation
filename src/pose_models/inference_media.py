"""Review pose adherence at the exact sampled frames, before video compression."""

from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch


# Intentionally slow playback for inspecting the nine sampled poses.
REVIEW_FPS = 4


def _rgb(clip: torch.Tensor) -> np.ndarray:
    if not torch.isfinite(clip).all():
        raise ValueError("cannot export nonfinite frames")
    pixels = clip.detach().float().clamp(0, 1).mul(255).round().byte()
    return pixels.permute(1, 2, 3, 0).cpu().numpy()


def _write_video(path: Path, frames: np.ndarray) -> None:
    _, height, width, _ = frames.shape
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-n",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", str(REVIEW_FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ],
        input=frames.tobytes(), check=True,
    )


def save_comparison(output_dir: Path, sample: dict, videos: dict[float, torch.Tensor]) -> None:
    """Save individual generations and a labelled, pixel-aligned comparison."""
    source = sample["video"]
    pose = sample["controls"]["pose_encoded"]
    indices = sample["video_frame_indices"].tolist()
    available = sample["pose_available"].tolist()
    if source.shape != pose.shape or any(v.shape != source.shape for v in videos.values()):
        raise ValueError("generated clips, pose maps and source must share a grid")

    columns = [_rgb(source), _rgb(pose)]
    labels = ["Source", "Pose map"]
    for strength, decoded in videos.items():
        frames = _rgb((decoded.float() + 1) / 2)
        name = f"pose_{strength}" if strength else "baseline"
        _write_video(output_dir / f"{name}.mp4", frames)
        columns.append(frames)
        labels.append(f"Pose {strength}" if strength else "Pose off")

    width = source.shape[-1]
    rows = []
    for i, index in enumerate(indices):
        header = np.full((26, width * len(columns), 3), (19, 24, 32), np.uint8)
        labels[0] = f"Frame {index}"
        labels[1] = "Pose map" if available[i] else "No pose"
        for j, label in enumerate(labels):
            cv2.putText(header, label, (j * width + 7, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (240, 244, 250), 1, cv2.LINE_AA)
        rows.append(np.vstack([header, np.hstack([c[i] for c in columns])]))

    sheet = cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(output_dir / "comparison.png"), sheet):
        raise OSError("could not write comparison.png")
    _write_video(output_dir / "comparison.mp4", np.stack(rows))
