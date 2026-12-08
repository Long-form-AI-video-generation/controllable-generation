"""Strict paired inputs for pose training, independent of vendor WAN imports."""

from __future__ import annotations

import torch

from .condition_encoder import PoseConditionEncoder


def prepare_pose_video(
    video: torch.Tensor,
    pose: torch.Tensor,
    *,
    video_frame_indices: torch.Tensor,
    pose_frame_indices: torch.Tensor,
) -> torch.Tensor:
    """Return VAE RGB in [-1,1] from aligned loader RGB and pose in [0,1].

    Indices are batched [B,T] original source-frame numbers. This establishes
    alignment, not annotation quality or permission to use a sample for training.
    No tensors are modified, padded, dropped or inferred as verified absence.
    """
    PoseConditionEncoder._validate_input(pose)
    if video.ndim != 5 or tuple(video.shape) != tuple(pose.shape):
        raise ValueError("video and pose must have matching [B,3,T,H,W] shapes")
    if video.shape[3] % 32 or video.shape[4] % 32:
        raise ValueError("video spatial dimensions must be multiples of 32")
    if not video.is_floating_point() or not torch.isfinite(video).all():
        raise ValueError("video must be finite floating point RGB in [0,1]")
    if video.amin() < 0 or video.amax() > 1:
        raise ValueError("video must be loader RGB in [0,1], not pre-normalized")
    expected = (video.shape[0], video.shape[2])
    for indices in (video_frame_indices, pose_frame_indices):
        if tuple(indices.shape) != expected:
            raise ValueError(f"frame indices must have shape {expected}")
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("frame indices must be integer source-frame numbers")
        if (indices < 0).any() or (indices[:, 1:] <= indices[:, :-1]).any():
            raise ValueError("source-frame indices must be nonnegative and increasing")
    if not torch.equal(video_frame_indices.cpu(), pose_frame_indices.cpu()):
        raise ValueError("video and pose source-frame indices do not match")
    return video * 2.0 - 1.0
