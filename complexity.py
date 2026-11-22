"""Model complexity accounting for the report's Params / FLOPs / latency table.

Uses torch.utils.flop_counter (no third-party dependency) to count the multiply-add
FLOPs of one forward pass at the stated input size, and times CUDA inference for
the encoders and for a full retrieval query.

    python complexity.py

FLOPs convention: 1 MAC = 2 FLOPs, counted for a single sample, fp32, 224x224
image and a 77-token caption (CLIP's maximum text length).

All timed calls run under torch.no_grad(); without it the autograd graph of every
repetition is retained and the process exhausts VRAM.
"""

import json
import os
import sys
import time

import bootstrap  # noqa: F401  (path setup)

import torch
from torch.utils.flop_counter import FlopCounterMode

import clip_utils

WARMUP = 5
REPEATS = 20
IMAGE_SIZE = 224
TEXT_LEN = 77


def say(*args):
    print(*args, flush=True)


def count_flops(fn):
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        fn()
    return counter.get_total_flops()


def latency(fn, repeats=REPEATS):
    with torch.no_grad():
        for _ in range(WARMUP):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            fn()
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeats


def main():
    model, proc = clip_utils.load_clip(bootstrap.CLIP_DIR)
    n_vis = sum(p.numel() for p in model.vision_model.parameters())
    n_txt = sum(p.numel() for p in model.text_model.parameters())
    n_proj = sum(p.numel() for p in model.visual_projection.parameters()) + sum(
        p.numel() for p in model.text_projection.parameters()
    )
    n_all = sum(p.numel() for p in model.parameters())
    say(f"params: vision {n_vis / 1e6:.2f}M  text {n_txt / 1e6:.2f}M  "
        f"projections {n_proj / 1e6:.2f}M  total {n_all / 1e6:.2f}M")

    pixel = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device="cuda")
    tokens = torch.randint(0, 49000, (1, TEXT_LEN), device="cuda")
    mask = torch.ones_like(tokens)

    say("\n[1/5] counting FLOPs (single sample)")
    f_img = count_flops(lambda: clip_utils._as_tensor(model.get_image_features(pixel_values=pixel)))
    say(f"  image {IMAGE_SIZE}x{IMAGE_SIZE}: {f_img / 1e9:.2f} GFLOPs")
    f_txt = count_flops(lambda: clip_utils._as_tensor(model.get_text_features(input_ids=tokens, attention_mask=mask)))
    say(f"  text {TEXT_LEN} tokens : {f_txt / 1e9:.2f} GFLOPs")
    torch.cuda.empty_cache()

    say("[2/5] single-sample latency")
    t_img = latency(lambda: clip_utils._as_tensor(model.get_image_features(pixel_values=pixel)))
    say(f"  image: {t_img * 1000:.2f} ms  ({1 / t_img:.0f} img/s)")
    t_txt = latency(lambda: clip_utils._as_tensor(model.get_text_features(input_ids=tokens, attention_mask=mask)))
    say(f"  text : {t_txt * 1000:.2f} ms  ({1 / t_txt:.0f} captions/s)")
    torch.cuda.empty_cache()

    say("[3/5] retrieval query over a 1k-image gallery")
    gallery = torch.randn(1000, 512, device="cuda")

    def query():
        feat = clip_utils._as_tensor(model.get_text_features(input_ids=tokens, attention_mask=mask))
        return feat @ gallery.T

    t_q = latency(query)
    say(f"  {t_q * 1000:.2f} ms  ({1 / t_q:.0f} queries/s)")
    torch.cuda.empty_cache()

    say("[4/5] batched throughput")
    t_img_b = t_txt_b = float("nan")
    try:
        pixel_b = torch.randn(128, 3, IMAGE_SIZE, IMAGE_SIZE, device="cuda")
        t_img_b = latency(lambda: clip_utils._as_tensor(model.get_image_features(pixel_values=pixel_b)), repeats=5)
        say(f"  image bs=128: {t_img_b * 1000:.1f} ms -> {128 / t_img_b:.0f} img/s")
        del pixel_b
        torch.cuda.empty_cache()
        tokens_b = torch.randint(0, 49000, (128, TEXT_LEN), device="cuda")
        mask_b = torch.ones_like(tokens_b)
        t_txt_b = latency(
            lambda: clip_utils._as_tensor(model.get_text_features(input_ids=tokens_b, attention_mask=mask_b)), repeats=5
        )
        say(f"  text  bs=128: {t_txt_b * 1000:.1f} ms -> {128 / t_txt_b:.0f} captions/s")
        del tokens_b, mask_b
        torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError:
        say("  [warn] OOM during batched timing, skipped")

    say("[5/5] cache size (fp16)")
    for split, n in (("train", 29000), ("val", 1014), ("test", 1000)):
        say(f"  {split:5} {n:6d} x 512 x 2 B = {n * 512 * 2 / 1e6:.1f} MB")

    record = {
        "params": {"vision": n_vis, "text": n_txt, "projections": n_proj, "total": n_all},
        "flops": {"image_224": f_img, "text_77": f_txt, "convention": "1 MAC = 2 FLOPs, batch 1, fp32"},
        "latency_ms": {
            "image_single": t_img * 1000,
            "text_single": t_txt * 1000,
            "query_1k_gallery": t_q * 1000,
            "image_batch128": t_img_b * 1000,
            "text_batch128": t_txt_b * 1000,
        },
        "throughput": {
            "image_single_per_s": 1 / t_img,
            "text_single_per_s": 1 / t_txt,
            "image_batch128_per_s": 128 / t_img_b if t_img_b == t_img_b else None,
            "text_batch128_per_s": 128 / t_txt_b if t_txt_b == t_txt_b else None,
        },
    }
    out = os.path.join(bootstrap.RECORDS, "complexity.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    say(f"\nsaved {out}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
