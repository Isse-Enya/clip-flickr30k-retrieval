"""CLIP helpers that hide transformers-version differences.

In transformers 5.x, `CLIPModel.get_{text,image}_features` returns a
`BaseModelOutputWithPooling` whose `.pooler_output` holds the *projected*
features; older versions return the tensor directly. Everything here normalizes
that into plain tensors so the training/eval code never branches on version.

Features are L2-normalized by default, which is what the retrieval metrics and
the symmetric contrastive loss both expect.
"""

import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

MAX_TEXT_LEN = 77


def load_clip(model_dir, device="cuda", dtype=torch.float32):
    model = CLIPModel.from_pretrained(model_dir, dtype=dtype).eval()
    proc = CLIPProcessor.from_pretrained(model_dir)
    return model.to(device), proc


def _as_tensor(output):
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("pooler_output", "text_embeds", "image_embeds", "last_hidden_state"):
        value = getattr(output, attr, None)
        if isinstance(value, torch.Tensor):
            return value
    raise TypeError(f"cannot extract features from {type(output).__name__}")


def encode_text(model, proc, texts, device="cuda", normalize=True, batch_size=256):
    """Encode a list of captions into (N, 512) features."""
    chunks = []
    for i in range(0, len(texts), batch_size):
        batch = proc(
            text=texts[i : i + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_TEXT_LEN,
        )
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            feat = _as_tensor(model.get_text_features(**batch))
        chunks.append(feat)
    feat = torch.cat(chunks, dim=0)
    return F.normalize(feat, dim=-1) if normalize else feat


def encode_images(model, proc, images, device="cuda", normalize=True, batch_size=128):
    """Encode PIL images or a preprocessed pixel tensor into (N, 512) features."""
    if isinstance(images, torch.Tensor):
        images = images.to(device)
    chunks = []
    if isinstance(images, torch.Tensor):
        for i in range(0, images.shape[0], batch_size):
            with torch.no_grad():
                feat = _as_tensor(model.get_image_features(pixel_values=images[i : i + batch_size]))
            chunks.append(feat)
    else:
        for i in range(0, len(images), batch_size):
            batch = proc(images=images[i : i + batch_size], return_tensors="pt")
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                feat = _as_tensor(model.get_image_features(**batch))
            chunks.append(feat)
    feat = torch.cat(chunks, dim=0)
    return F.normalize(feat, dim=-1) if normalize else feat


def preprocess_images(proc, images):
    """Images -> pixel tensor on CPU, ready to cache."""
    return proc(images=images, return_tensors="pt")["pixel_values"]
