"""Prepare frozen WAN text features before allocating the video model."""

import hashlib
import os
from pathlib import Path
import tempfile

import torch

from scripts.pose.bundle_io import file_hash


TOKENIZER = "google/umt5-xxl"
TEXT_LENGTH = 512
TEXT_DIM = 4096
SCHEMA = "wan-umt5-xxl-bf16-v1"


def _load_encoder(weights, device):
    from wan.modules.t5 import T5EncoderModel

    # WAN constructs the FP32 module before casting. Move only the loaded BF16
    # model to the GPU so the temporary full-precision copy stays off the GPU.
    encoder = T5EncoderModel(
        text_len=TEXT_LENGTH, dtype=torch.bfloat16, device="cpu",
        checkpoint_path=str(weights), tokenizer_path=TOKENIZER,
    )
    encoder.model.to(device).requires_grad_(False).eval()
    return encoder


def _digest(embedding):
    if (not isinstance(embedding, torch.Tensor) or embedding.dtype != torch.float32
            or embedding.ndim != 2 or embedding.shape[1] != TEXT_DIM
            or not 0 < embedding.shape[0] <= TEXT_LENGTH
            or not torch.isfinite(embedding).all()):
        raise ValueError("Invalid WAN caption embedding")
    return hashlib.sha256(embedding.numpy().tobytes()).hexdigest()


def _save(path, key, embedding):
    # Publish each caption independently so an interrupted pass can resume.
    payload = {"key": key, "embedding": embedding, "sha256": _digest(embedding)}
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@torch.no_grad()
def prepare_captions(captions, model_dir, directory, device, log):
    """Return CPU features keyed by exact caption, with no live T5 model."""
    weights = Path(model_dir) / "models_t5_umt5-xxl-enc-bf16.pth"
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    unique = list(dict.fromkeys(captions))
    log("caption_cache_start", captions=len(unique))
    identity = f"{SCHEMA}:{TOKENIZER}:{TEXT_LENGTH}:{file_hash(weights)}"
    encoder = None
    features = {}
    created = 0
    for caption in unique:
        key = hashlib.sha256(f"{identity}:{caption}".encode()).hexdigest()
        path = directory / f"{key}.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["key"] != key or saved["sha256"] != _digest(saved["embedding"]):
                raise ValueError(f"Caption cache mismatch: {path}")
            features[caption] = saved["embedding"]
            continue

        if encoder is None:
            log("caption_t5_start")
            encoder = _load_encoder(weights, device)
            log("caption_t5_loaded")
        embedding = encoder([caption], device=device)[0].to(device="cpu", dtype=torch.float32)
        _save(path, key, embedding)
        features[caption] = embedding
        created += 1
        log("caption_saved", completed=len(features), total=len(unique))

    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    log("caption_cache_ready", created=created, reused=len(features) - created)
    return features
