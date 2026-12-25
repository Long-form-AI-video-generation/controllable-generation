"""Load aligned pose controls and reference frames for standalone inference."""

from pathlib import Path

import cv2
import numpy as np
import torch

from .training_dataset import PoseTrainingDataset


def _reference_frames(path: Path, indices: list[int]) -> torch.Tensor:
    """Decode in order, skipping only frames absent from the saved selection."""
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not capture.isOpened():
            raise RuntimeError(f"could not open reference video: {path}")
        position = 0
        for index in indices:
            while position < index:
                if not capture.grab():
                    raise ValueError(f"{path}: missing reference frame {index}")
                position += 1
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError(f"{path}: missing reference frame {index}")
            position += 1
            frames.append(cv2.cvtColor(cv2.resize(frame, (128, 128)), cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    return torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).float().div_(255)


def _external_sample(pose_path: Path, video_path: Path, prompt: str) -> dict:
    with np.load(pose_path, allow_pickle=False) as archive:
        pose = archive["pose_encoded"]
        indices = archive["source_frame_indices"]
    if indices.ndim != 1 or indices.dtype.kind not in "iu" or not indices.size:
        raise ValueError("expected a nonempty vector of integer source frame indices")
    selection = indices.tolist()
    if selection[0] < 0 or any(a >= b for a, b in zip(selection, selection[1:])):
        raise ValueError("source frame indices must be nonnegative and strictly increasing")
    if (len(selection) - 1) % 4:
        raise ValueError("WAN requires 4n+1 pose frames")
    if (
        pose.shape != (3, len(selection), 128, 128) or pose.dtype != np.float32
        or not np.isfinite(pose).all() or pose.min() < 0 or pose.max() > 1
    ):
        raise ValueError("expected float32 pose maps [3,T,128,128] in [0,1]")
    available = np.any(pose > 0, axis=(0, 2, 3))
    if not available.any():
        raise ValueError("no usable pose frames in the supplied archive")
    return {
        "video_id": video_path.stem, "shot_id": "external", "caption": prompt,
        "video": _reference_frames(video_path, selection),
        "controls": {"pose_encoded": torch.from_numpy(pose)},
        "pose_available": torch.from_numpy(available),
        "video_frame_indices": torch.tensor(selection),
        "pose_frame_indices": torch.tensor(selection),
    }


def load_sample(args) -> tuple[dict, Path]:
    if args.pose_npz is not None:
        return _external_sample(args.pose_npz, args.ref_video, args.prompt), args.pose_npz

    dataset = PoseTrainingDataset(args.batch, args.filtered, split=args.split, video_id=args.video_id)
    if len(dataset) != 1:
        raise ValueError(
            f"expected one eligible clip for {args.video_id!r} in {args.split}, found {len(dataset)}"
        )
    sample = dataset[0]
    return sample, args.filtered / sample["video_id"] / sample["shot_id"] / "filtered.npz"
