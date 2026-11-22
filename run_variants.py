"""Compare image preprocessings end to end: cache features, retrain, evaluate.

Each variant changes the frozen vision features, so the text tower must be retrained
before the comparison means anything. Everything else (LoRA-free full text tower,
2048 gallery negatives, 3600 steps, lr 1e-5) is held fixed and matches the current
best single-view run (0.727), which is the reference point.

    python run_variants.py --variants pad two padcrop
"""

import argparse
import json
import os
import subprocess
import sys
import time

import bootstrap  # noqa: F401  (path setup)

import clip_utils
import flickr_data
import variants

SPLITS = ("train", "val", "test")


def prepare(model, proc, df, variant):
    for split in SPLITS:
        variants.build_cache(model, proc, df, split, variant)


def train(variant, tag, steps):
    cmd = [
        sys.executable, "train.py",
        "--tag", tag, "--variant", variant,
        "--unfreeze-layers", "12", "--extra-neg", "2048",
        "--lr", "1e-5", "--seed", "0", "--steps", str(steps),
    ]
    print("  " + " ".join(cmd[1:]), flush=True)
    return subprocess.run(cmd, cwd=bootstrap.ROOT, stdout=None, stderr=subprocess.DEVNULL).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["pad", "two", "padcrop"])
    ap.add_argument("--steps", type=int, default=3600)
    args = ap.parse_args()

    df = flickr_data.load_annotations()
    model, proc = clip_utils.load_clip(bootstrap.CLIP_DIR)  # vision tower is frozen
    rows = []

    for variant in args.variants:
        t0 = time.time()
        print(f"\n=== {variant} ===", flush=True)
        prepare(model, proc, df, variant)
        tag = f"v{variant}_u12q2048"
        code = train(variant, tag, args.steps)
        record_path = os.path.join(bootstrap.RECORDS, f"{tag}.json")
        if code == 0 and os.path.exists(record_path):
            with open(record_path, encoding="utf-8") as f:
                rec = json.load(f)
            m = rec["test"]
            rows.append((variant, m["t2i_R@1"], m["t2i_R@5"], m["i2t_R@1"], m["i2t_R@5"]))
            print(f"  -> t2i {m['t2i_R@1']:.3f}/{m['t2i_R@5']:.3f}  i2t {m['i2t_R@1']:.3f}/{m['i2t_R@5']:.3f}"
                  f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        else:
            print(f"  !! failed (exit {code})", flush=True)

    print("\n=== summary (test) ===")
    print(f"{'variant':10} {'t2i R@1':>8} {'t2i R@5':>8} {'i2t R@1':>8} {'i2t R@5':>8}")
    print(f"{'base (ref)':10} {'0.727':>8} {'0.921':>8} {'0.872':>8} {'0.977':>8}")
    for variant, a, b, c, d in rows:
        print(f"{variant:10} {a:8.3f} {b:8.3f} {c:8.3f} {d:8.3f}")


if __name__ == "__main__":
    main()
