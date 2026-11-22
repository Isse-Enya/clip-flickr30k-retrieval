"""Aggregate run records into the paper's tables and figures.

Runs are named <family><setting>_s<seed>, e.g. u4_s1 (unfreeze 4 layers, seed 1),
bs256_s0, lr3e-4_s0, lora8_s2. Every table reports mean ± std across seeds.

    python make_figures.py
"""

import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

import bootstrap  # noqa: F401  (path setup)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAMILIES = ("u", "bs", "lr", "lora")
DEPTH_LABEL = {"u0": "projection only", "u2": "last 2 layers", "u4": "last 4 layers",
               "u12": "full text tower", "lora8": "LoRA r=8"}
BATCH_LABEL = {"bs32": "32", "u0": "128", "bs256": "256"}
LR_LABEL = {"lr1e-5": "1e-5", "u2": "5e-5", "lr3e-4": "3e-4"}

# Setting families added by the tier-1 follow-up experiments.
NEG_LABEL = {"lora8": "128 (in-batch only)", "q2048": "2048", "q8192": "8192"}
SMALL_BATCH_LABEL = {"bs32": "in-batch only", "bs32q2048": "+2048 gallery negatives"}
LOSS_LABEL = {"q2048": "softmax", "temp": "softmax + learnable T", "siglip": "SigLIP (sigmoid)"}
PREPROC_LABEL = {
    "u12q2048": "centre crop (stock CLIP)",
    "vpad_u12q2048": "pad to square",
    "vtwo_u12q2048": "two overlapping squares",
    "vpadcrop_u12q2048": "pad + centre crop",
}
KNOWN = (set(DEPTH_LABEL) | set(BATCH_LABEL) | set(LR_LABEL) | set(NEG_LABEL)
         | set(SMALL_BATCH_LABEL) | set(LOSS_LABEL) | set(PREPROC_LABEL) | {"u12q2048"})

# Ordered headline table: the progression from the frozen backbone to the best config.
MAIN_ORDER = [
    ("u0", "projection only"),
    ("u2", "last 2 layers"),
    ("u4", "last 4 layers"),
    ("lora8", "LoRA r=8"),
    ("q2048", "LoRA r=8 + 2048 negatives"),
    ("siglip", "LoRA r=8 + 2048 neg + SigLIP"),
    ("u12", "full text tower"),
    ("u12q2048", "full tower + 2048 negatives"),
]

# Shorter axis labels so the bar chart stays legible.
SHORT_LABEL = {
    "u0": "projection\nonly",
    "u2": "last 2\nlayers",
    "u4": "last 4\nlayers",
    "lora8": "LoRA\nr=8",
    "q2048": "LoRA +\n2048 neg",
    "siglip": "LoRA + 2048\n+ SigLIP",
    "u12": "full\ntower",
    "u12q2048": "full tower\n+ 2048 neg",
}


def load_runs():
    runs = {}
    for path in glob.glob(os.path.join(bootstrap.RECORDS, "*.json")):
        tag = os.path.splitext(os.path.basename(path))[0]
        setting, sep, seed = tag.rpartition("_s")
        if not sep or not seed.isdigit() or setting not in KNOWN:
            continue
        with open(path, encoding="utf-8") as f:
            runs[tag] = json.load(f)
    return runs


def zeroshot():
    path = os.path.join(bootstrap.RECORDS, "zeroshot_baseline.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def group(runs, key):
    """key -> list of records, e.g. 'u4' -> [u4_s0, u4_s1, u4_s2]."""
    out = defaultdict(list)
    for tag, rec in runs.items():
        setting = tag.rsplit("_s", 1)[0]
        if setting == key or (key == "u0" and setting == "u0"):
            out[key].append(rec)
    return out[key]


def summarize(records, field):
    vals = np.array([r["test"][field] for r in records])
    return (vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0, len(vals))


def fmt(mean, std):
    return f"{mean:.3f} ± {std:.3f}" if std else f"{mean:.3f}"


def table_head():
    return ["| config | seeds | t2i R@1 | t2i R@5 | t2i MedR | i2t R@1 | i2t R@5 | i2t MedR |",
            "|---|---|---|---|---|---|---|---|"]


def row(name, records):
    cells = [name, str(len(records))]
    for field in ("t2i_R@1", "t2i_R@5", "t2i_MedR", "i2t_R@1", "i2t_R@5", "i2t_MedR"):
        m, s, _ = summarize(records, field)
        cells.append(fmt(m, s) if field.endswith("R@1") or field.endswith("R@5") else f"{m:.0f}")
    return "| " + " | ".join(cells) + " |"


def main_table(runs):
    lines = table_head()
    zs = zeroshot()
    if zs:
        m = zs["test"]
        lines.append(
            f"| zero-shot CLIP | – | {m['t2i_R@1']:.3f} | {m['t2i_R@5']:.3f} | {m['t2i_MedR']:.0f} "
            f"| {m['i2t_R@1']:.3f} | {m['i2t_R@5']:.3f} | {m['i2t_MedR']:.0f} |"
        )
    for key, label in MAIN_ORDER:
        recs = group(runs, key)
        if recs:
            lines.append(row(label, recs))
    return "\n".join(lines)


def sweep_table(title, mapping, runs):
    lines = [f"\n### {title}\n"] + table_head()
    for key, label in mapping.items():
        recs = group(runs, key)
        if recs:
            lines.append(row(label, recs))
    return "\n".join(lines)


def sweep_figure(mapping, runs, xlabel, ax):
    labels, t2i_m, t2i_s, i2t_m, i2t_s = [], [], [], [], []
    for key, label in mapping.items():
        recs = group(runs, key)
        if not recs:
            continue
        labels.append(label)
        a, b, _ = summarize(recs, "t2i_R@1")
        t2i_m.append(a)
        t2i_s.append(b)
        a, b, _ = summarize(recs, "i2t_R@1")
        i2t_m.append(a)
        i2t_s.append(b)
    x = np.arange(len(labels))
    ax.errorbar(x, t2i_m, yerr=t2i_s, marker="o", capsize=3, label="t2i R@1")
    ax.errorbar(x, i2t_m, yerr=i2t_s, marker="s", capsize=3, label="i2t R@1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Recall@1")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def fig_curves(runs):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    for key in ("u0", "u2", "u4", "u12"):
        recs = group(runs, key)
        if not recs:
            continue
        steps = [h["step"] for h in recs[0]["history"]]
        for ax, field in zip(axes, ("t2i_R@1", "i2t_R@1")):
            curves = np.array([[h["val"][field] for h in r["history"]] for r in recs])
            mean, std = curves.mean(0), curves.std(0)
            ax.plot(steps, mean, marker="o", ms=3, label=DEPTH_LABEL[key])
            if len(recs) > 1:
                ax.fill_between(steps, mean - std, mean + std, alpha=0.15)
    for ax, title in zip(axes, ["Text-to-image R@1", "Image-to-text R@1"]):
        ax.set_xlabel("optimisation step")
        ax.set_ylabel("Recall@1 (val)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(bootstrap.FIGURES, "fig_curves.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_bars(runs):
    order = [(k, lbl) for k, lbl in MAIN_ORDER if group(runs, k)]
    labels, t2i_m, t2i_s, i2t_m, i2t_s = [], [], [], [], []
    zs = zeroshot()
    if zs:
        labels.append("zero-shot")
        t2i_m.append(zs["test"]["t2i_R@1"])
        t2i_s.append(0)
        i2t_m.append(zs["test"]["i2t_R@1"])
        i2t_s.append(0)
    for key, label in order:
        recs = group(runs, key)
        labels.append(SHORT_LABEL.get(key, label))
        a, b, _ = summarize(recs, "t2i_R@1")
        t2i_m.append(a)
        t2i_s.append(b)
        a, b, _ = summarize(recs, "i2t_R@1")
        i2t_m.append(a)
        i2t_s.append(b)
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    ax.bar(x - w / 2, t2i_m, w, yerr=t2i_s, capsize=3, label="t2i R@1")
    ax.bar(x + w / 2, i2t_m, w, yerr=i2t_s, capsize=3, label="i2t R@1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Recall@1 (test)")
    ax.set_ylim(0.55, 0.90)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(bootstrap.FIGURES, "fig_bars.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_ablation(runs):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    sweep_figure(BATCH_LABEL, runs, "batch size", axes[0])
    axes[0].set_title("batch size (projection-only)")
    sweep_figure(LR_LABEL, runs, "learning rate", axes[1])
    axes[1].set_title("learning rate (last 2 layers)")
    fig.tight_layout()
    out = os.path.join(bootstrap.FIGURES, "fig_ablation.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_loss(runs):
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for key in ("u0", "u2", "u4", "u12"):
        recs = group(runs, key)
        if not recs:
            continue
        steps = [h["step"] for h in recs[0]["history"]]
        curves = np.array([[h["loss"] for h in r["history"]] for r in recs])
        ax.plot(steps, curves.mean(0), marker="o", ms=3, label=DEPTH_LABEL[key])
    ax.set_xlabel("optimisation step")
    ax.set_ylabel("InfoNCE loss (train)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(bootstrap.FIGURES, "fig_loss.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_negpool(runs):
    xs = {"lora8": 128, "q2048": 2048, "q8192": 8192}
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    for field, marker, label in (("t2i_R@1", "o", "t2i R@1"), ("i2t_R@1", "s", "i2t R@1")):
        pts = []
        for key, x in xs.items():
            recs = group(runs, key)
            if not recs:
                continue
            mean, std, _ = summarize(recs, field)
            pts.append((x, mean, std))
        if pts:
            ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                        marker=marker, capsize=3, label=label)
    ax.set_xscale("log")
    ax.set_xticks([128, 2048, 8192])
    ax.set_xticklabels(["128\n(in-batch)", "2048", "8192"])
    ax.set_xlabel("negatives per caption")
    ax.set_ylabel("Recall@1 (test)")
    ax.set_title("Negatives drawn from the frozen gallery (LoRA r=8)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(bootstrap.FIGURES, "fig_negpool.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main():
    runs = load_runs()
    if not runs:
        print("no runs found yet")
        return
    text = "## Main comparison (test, mean ± std over seeds)\n\n" + main_table(runs)
    text += sweep_table("Batch size (projection-only)", BATCH_LABEL, runs)
    text += sweep_table("Learning rate (last 2 layers)", LR_LABEL, runs)
    text += sweep_table("Negative pool size (LoRA r=8)", NEG_LABEL, runs)
    text += sweep_table("Small batch rescued by gallery negatives (projection-only)", SMALL_BATCH_LABEL, runs)
    text += sweep_table("Loss and temperature (LoRA + 2048 negatives)", LOSS_LABEL, runs)
    text += sweep_table("Image preprocessing (full tower + 2048 negatives)", PREPROC_LABEL, runs)
    print(text)
    with open(os.path.join(bootstrap.RESULTS, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# Flickr30k retrieval results\n\n" + text + "\n")
    for fn in (fig_curves, fig_bars, fig_ablation, fig_loss, fig_negpool):
        print("wrote", fn(runs))


if __name__ == "__main__":
    main()
