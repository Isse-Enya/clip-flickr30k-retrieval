"""Drive the full experiment grid, one run at a time.

Every run is a separate `train.py` process so a failure cannot corrupt the rest,
and finished runs are skipped, which makes the suite resumable.

    python run_suite.py --suite all        # everything
    python run_suite.py --suite main       # depth sweep only

Grid (all at a fixed 3600 optimisation steps, val every 300):

    main   unfreeze {0,2,4,12}  x seeds {0,1,2}   lr 1e-4 / 5e-5 / 2e-5 / 1e-5 per depth
    batch  bs {32,256}          x seeds {0,1}     (bs=128 reuses the u0 runs)
    lr     lr {1e-5,3e-4}       x seeds {0,1}     (lr=5e-5 reuses the u2 runs)
    lora   LoRA r=8             x seeds {0,1,2}
"""

import argparse
import json
import os
import subprocess
import sys
import time

import bootstrap  # noqa: F401  (path setup)

STEPS = 3600
EVAL_EVERY = 300
DEPTH_LR = {0: 1e-4, 2: 5e-5, 4: 2e-5, 12: 1e-5}


def runs_main():
    # u12 (full text tower) is a single-seed upper-bound reference: at batch 128 it
    # saturates the 12 GB card, so it runs with gradient checkpointing (same maths,
    # less activation memory) and takes ~12 min instead of ~60.
    seeds_for = {12: (0,)}
    for depth in (0, 2, 4, 12):
        for seed in seeds_for.get(depth, (0, 1, 2)):
            extra = ["--grad-checkpoint"] if depth == 12 else []
            yield f"u{depth}_s{seed}", [
                "--unfreeze-layers", str(depth), "--lr", str(DEPTH_LR[depth]), "--seed", str(seed), *extra,
            ]


def runs_batch():
    for bs in (32, 256):
        for seed in (0, 1):
            yield f"bs{bs}_s{seed}", [
                "--unfreeze-layers", "0", "--lr", "1e-4", "--seed", str(seed), "--batch-size", str(bs),
            ]


def runs_lr():
    for lr in ("1e-5", "3e-4"):
        for seed in (0, 1):
            yield f"lr{lr}_s{seed}", [
                "--unfreeze-layers", "2", "--lr", lr, "--seed", str(seed),
            ]


def runs_lora():
    # LoRA adapters put every transformer layer into the backward graph, so memory
    # behaves like the full-tower run: gradient checkpointing keeps it on-card.
    for seed in (0, 1):
        yield f"lora8_s{seed}", [
            "--unfreeze-layers", "0", "--lora-rank", "8", "--lora-alpha", "16",
            "--lr", "1e-4", "--seed", str(seed), "--grad-checkpoint",
        ]


SUITES = {"main": runs_main, "batch": runs_batch, "lr": runs_lr, "lora": runs_lora}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    ap.add_argument("--force", action="store_true", help="re-run even if a record exists")
    args = ap.parse_args()

    names = list(SUITES) if args.suite == "all" else [args.suite]
    plan = []
    for name in names:
        for tag, extra in SUITES[name]():
            plan.append((name, tag, extra))

    print(f"{len(plan)} runs planned, {args.steps} steps each", flush=True)
    t0 = time.time()
    done, skipped, failed = 0, 0, []
    for i, (name, tag, extra) in enumerate(plan, 1):
        record = os.path.join(bootstrap.RECORDS, f"{tag}.json")
        if os.path.exists(record) and not args.force:
            print(f"[{i}/{len(plan)}] skip {tag} (already done)", flush=True)
            skipped += 1
            continue
        cmd = [
            sys.executable, "train.py", "--tag", tag,
            "--steps", str(args.steps), "--eval-every", str(args.eval_every),
            *extra,
        ]
        print(f"\n[{i}/{len(plan)}] {name}: {tag}", flush=True)
        start = time.time()
        code = subprocess.run(cmd, cwd=bootstrap.ROOT, stdout=None, stderr=subprocess.DEVNULL).returncode
        if code != 0:
            failed.append(tag)
            print(f"  FAILED {tag} (exit {code})", flush=True)
        else:
            done += 1
            print(f"  ok in {(time.time() - start) / 60:.1f} min", flush=True)
        with open(os.path.join(bootstrap.RESULTS, "suite_progress.json"), "w", encoding="utf-8") as f:
            json.dump(
                {"done": done, "skipped": skipped, "failed": failed, "total": len(plan),
                 "elapsed_min": (time.time() - t0) / 60},
                f, indent=2,
            )

    print(f"\nfinished: {done} ran, {skipped} skipped, {len(failed)} failed in {(time.time() - t0) / 60:.1f} min")
    if failed:
        print("failed tags:", ", ".join(failed))


if __name__ == "__main__":
    main()
