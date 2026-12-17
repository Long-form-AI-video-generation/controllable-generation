"""Load aligned filtered pose controls for an explicit training or validation run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from scripts.pose.bundle_io import file_hash
from scripts.pose.prepare_shot_pilot import load_inputs, select_shot
from src.data.frame_sampling import resolve_frame_interval, select_frame_indices


class PoseTrainingDataset(Dataset):
    """Pair replay outputs with the extraction batch's videos and frozen split.

    Replay outputs live under `filtered_root / video_id / shot_id` and are
    produced by `scripts.pose.filter_predictions --batch`. Selecting a clip here
    checks that it has a pose signal, without asserting annotation quality.
    Pass a video ID to verify only that video's files after checking the batch plan.
    """

    def __init__(self, batch_root, filtered_root, *, split="train", video_id=None):
        batch_root = Path(batch_root)
        filtered_root = Path(filtered_root)
        if split not in {"train", "val"}:
            raise ValueError("pose development split must be train or val")
        batch = json.loads((batch_root / "batch.json").read_text())
        config = batch["config"]
        fingerprint = hashlib.sha256(
            json.dumps(batch, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        for field in ("annotations", "split_manifest"):
            if file_hash(config[field]) != batch["input_hashes"][field]:
                raise ValueError(f"extraction input changed: {field}")
        annotations, splits = load_inputs(config["annotations"], config["split_manifest"])
        planned = [
            (shot["video_id"], shot["shot_id"])
            for shot in config["shots"]
            if shot["video_id"] in splits[split]
        ]
        if not planned or len(set(planned)) != len(planned):
            raise ValueError(f"empty or duplicate shot list for {split}")
        if split == "train":
            expected = {
                (str(row["video_id"]), str(row["shot_id"]))
                for row in annotations
                if str(row["video_id"]) in splits[split]
            }
            if set(planned) != expected or {vid for vid, _ in planned} != splits[split]:
                raise ValueError("extraction batch does not cover the frozen training split")
        if video_id is not None:
            planned = [(vid, shot_id) for vid, shot_id in planned if vid == video_id]

        self.samples = []
        self.skipped_empty = []
        self.skipped_short = []
        self.complete_count = 0
        self.partial_count = 0
        verified_videos = set()
        for video_id, shot_id in planned:
            annotation, partition = select_shot(annotations, splits, video_id, shot_id)
            shot = Path(video_id) / shot_id
            source = json.loads((batch_root / "bundles" / shot / "manifest.json").read_text())
            video_path = Path(config["videos_dir"]) / f"{video_id}.mp4"
            expected_hash = batch["source_video_sha256"][video_id]
            if (
                source["batch_identity"] != fingerprint
                or (source["video_id"], source["shot_id"], source["partition"])
                != (video_id, shot_id, partition)
                or source["source_video_sha256"] != expected_hash
            ):
                raise ValueError(f"{shot}: source bundle does not match the extraction batch")
            if video_id not in verified_videos:
                if file_hash(video_path) != expected_hash:
                    raise ValueError(f"{shot}: source video changed after extraction")
                verified_videos.add(video_id)

            channels, count, height, width = source["shape_cthw"]
            interval = resolve_frame_interval(
                int(annotation["segment_start_frame"]), int(annotation["segment_end_frame"]),
                source["source_frame_count"],
            )
            if (
                (channels, count, height, width) != (3, config["num_frames"], config["size"], config["size"])
                or count <= 0 or (count - 1) % 4
                or min(height, width) <= 0 or height % 32 or width % 32
            ):
                raise ValueError(f"{shot}: need 4n+1 frames and dimensions divisible by 32")
            indices = select_frame_indices(*interval, count)
            if (
                source["source_interval_half_open"] != list(interval)
                or source["source_frame_indices"] != indices.tolist()
            ):
                raise ValueError(f"{shot}: source frame indices do not match video sampling")

            filtered = filtered_root / shot
            replay = json.loads((filtered / "manifest.json").read_text())
            keys = (
                "video_id", "shot_id", "raw_predictions_sha256", "shape_cthw",
                "source_frame_indices", "sigma_pixels",
            )
            if (
                any(replay[key] != source[key] for key in keys)
                or replay["policy"] != "confidence_weighted_leg_mask_v1"
            ):
                raise ValueError(f"{shot}: filtered replay does not match the source bundle")
            if "filtered_sha256" not in replay:
                raise ValueError(f"{shot}: regenerate this filtered replay with the current filter_predictions")
            pose_path = filtered / "filtered.npz"
            if file_hash(pose_path) != replay["filtered_sha256"]:
                raise ValueError(f"{shot}: filtered pose archive hash mismatch")
            with np.load(pose_path, allow_pickle=False) as data:
                pose = data["pose_encoded"]
                pose_indices = data["source_frame_indices"]
            if pose_indices.dtype.kind not in "iu" or not np.array_equal(pose_indices, indices):
                raise ValueError(f"{shot}: filtered map frame indices do not match the video")
            if (
                pose.shape != (3, count, height, width) or pose.dtype != np.float32
                or not np.isfinite(pose).all() or pose.min() < 0 or pose.max() > 1
            ):
                raise ValueError(f"{shot}: invalid filtered pose maps")
            if interval[1] - interval[0] < count:
                self.skipped_short.append((video_id, shot_id))
                continue
            pose_available = np.any(pose > 0, axis=(0, 2, 3))
            if not pose_available.any():
                self.skipped_empty.append((video_id, shot_id))
                continue

            caption = annotation.get("narrative_caption") or annotation.get("descriptive_caption")
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(f"{shot}: missing caption")
            self.complete_count += int(pose_available.all())
            self.partial_count += int(not pose_available.all())
            self.samples.append((
                video_path, video_id, shot_id, caption, torch.from_numpy(pose),
                torch.from_numpy(indices), torch.from_numpy(pose_available),
            ))

    @property
    def captions(self):
        """Eligible captions in sample order, without decoding video frames."""
        return [sample[3] for sample in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, video_id, shot_id, caption, pose, indices, pose_available = self.samples[index]
        height, width = pose.shape[-2:]
        frames = []
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise RuntimeError(f"could not open video: {path}")
            for frame_index in indices.tolist():
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
                    raise RuntimeError(f"{path}: could not seek to frame {frame_index}")
                ok, bgr = capture.read()
                if not ok or bgr is None:
                    raise RuntimeError(f"{path}: could not decode frame {frame_index}")
                frames.append(cv2.cvtColor(cv2.resize(bgr, (width, height)), cv2.COLOR_BGR2RGB))
        finally:
            capture.release()
        video = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).float().div_(255)
        return {
            "video": video, "caption": caption, "video_id": video_id, "shot_id": shot_id,
            "controls": {"pose_encoded": pose}, "pose_available": pose_available,
            "video_frame_indices": indices, "pose_frame_indices": indices.clone(),
        }
