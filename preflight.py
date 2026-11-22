"""Pre-flight check required before formal training.

Verifies, in order:
  1. torch sees the GPU and reports its capacity,
  2. the local CLIP checkpoint loads and runs (no network),
  3. parameter counts and peak VRAM for representative batch sizes,
  4. image-encoder throughput, which sizes the feature-cache step,
  5. one real image+text pair end to end, to confirm the data path.

    python preflight.py
"""

import os
import time

import bootstrap  # noqa: F401  (path setup)

import torch
from PIL import Image

import clip_utils

MODEL_DIR = bootstrap.CLIP_DIR
BATCH_SIZES = [32, 128]


def vram_gb():
    return torch.cuda.max_memory_allocated() / 1e9


def human_params(n):
    return f"{n / 1e6:.1f}M"


def main():
    bootstrap.describe()
    print(f"checkpoint  {MODEL_DIR}")

    model, proc = clip_utils.load_clip(MODEL_DIR, device="cpu")

    n_vis = sum(p.numel() for p in model.vision_model.parameters())
    n_txt = sum(p.numel() for p in model.text_model.parameters())
    n_all = sum(p.numel() for p in model.parameters())
    print(f"\nparams      vision {human_params(n_vis)}  text {human_params(n_txt)}  total {human_params(n_all)}")
    cfg = model.config.vision_config
    print(f"image_size  {cfg.image_size}  patch {cfg.patch_size}  layers {cfg.num_hidden_layers}")
    print(f"text width  {model.config.text_config.hidden_size}  max_pos {model.config.text_config.max_position_embeddings}")

    model = model.to("cuda")

    # --- text branch ---
    texts = ["a dog running on the grass", "two children playing with a ball"]
    t0 = time.time()
    tf = clip_utils.encode_text(model, proc, texts)
    torch.cuda.synchronize()
    print(f"\ntext forward  shape={tuple(tf.shape)}  norm={tf.norm(dim=-1).mean():.4f}  {(time.time() - t0) * 1000:.1f} ms")

    # --- image branch at several batch sizes ---
    size = cfg.image_size
    print()
    for bs in BATCH_SIZES:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        dummy = torch.randn(bs, 3, size, size, device="cuda")
        t0 = time.time()
        feat = clip_utils.encode_images(model, proc, dummy)
        torch.cuda.synchronize()
        dt = time.time() - t0
        print(
            f"image bs={bs:4d}  feat={tuple(feat.shape)}  {dt * 1000:7.1f} ms  "
            f"{bs / dt:6.1f} img/s  peak {vram_gb():.2f} GB"
        )
        del dummy, feat

    # --- projected cache cost ---
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    dummy = torch.randn(128, 3, size, size, device="cuda")
    t0 = time.time()
    clip_utils.encode_images(model, proc, dummy)
    torch.cuda.synchronize()
    dt = time.time() - t0
    rate = 128 / dt
    print(
        f"\nfrozen-backbone cache pass over 31,014 images: ~{31014 / rate / 60:.1f} min"
        f"  (peak {vram_gb():.2f} GB)"
    )

    # --- one real sample ---
    sample = os.path.join(bootstrap.IMAGES, "1000092795.jpg")
    if os.path.exists(sample):
        img = Image.open(sample).convert("RGB")
        with torch.no_grad():
            image_feat = clip_utils.encode_images(model, proc, [img])
            text_feat = clip_utils.encode_text(
                model, proc, ["Two young guys with shaggy hair look at their hands."]
            )
        sim = (image_feat @ text_feat.T).item()
        print(f"\nreal sample  {os.path.basename(sample)} {img.size}  cosine(image, caption) = {sim:.3f}")
        print(f"  logit_scale = {model.logit_scale.exp().item():.1f}")
    else:
        print(f"\n[warn] sample image missing: {sample}")


if __name__ == "__main__":
    main()
