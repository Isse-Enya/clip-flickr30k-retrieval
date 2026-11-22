"""Qualitative retrieval showcase figures for the report.

    python showcase.py [--tag last4] [--queries 4]

Writes:
    results/figures/fig_t2i_grid.png   captions -> top-5 images (green = correct)
    results/figures/fig_i2t.png        image    -> top-5 retrieved captions
"""

import argparse
import os

import bootstrap  # noqa: F401  (path setup)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageDraw

import clip_utils
import evaluate as E
import flickr_data


def load_model(tag, device="cuda"):
    model, proc = clip_utils.load_clip(bootstrap.CLIP_DIR, device=device)
    ckpt = os.path.join(bootstrap.CHECKPOINTS, f"{tag}.pt")
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float().to(device) for k, v in state.items()}, strict=False)
        print(f"loaded {ckpt}")
    else:
        print(f"[warn] no checkpoint for {tag}, using zero-shot weights")
    return model.eval(), proc


def frame(path, correct):
    with Image.open(path) as im:
        im = im.convert("RGB")
    im.thumbnail((200, 200))
    canvas = Image.new("RGB", (im.width + 6, im.height + 6), (0, 160, 0) if correct else (200, 0, 0))
    canvas.paste(im, (3, 3))
    return canvas


def fig_t2i(model, proc, df, n_queries=4, device="cuda"):
    import textwrap

    part = df[df["split"] == "test"].reset_index(drop=True)
    img_feats, texts, cap2img, img2caps = E.build_corpus("test", df)
    img_feats = img_feats.to(device)
    txt_feats = clip_utils.encode_text(model, proc, texts, device=device)
    sims = txt_feats @ img_feats.T

    # one caption per image, sampled across the split for variety
    step = max(1, len(part) // n_queries)
    picks = list(range(0, min(len(part) * 5, n_queries * step), step))[:n_queries]

    top = 0.94
    row_h = top / n_queries
    fig = plt.figure(figsize=(12, 2.1 * n_queries + 0.5))
    for row, cap_idx in enumerate(picks):
        caption = textwrap.fill(texts[cap_idx], 34)
        target = int(cap2img[cap_idx])
        topk = sims[cap_idx].topk(5).indices.tolist()
        y = top - (row + 1) * row_h
        ax_txt = fig.add_axes([0.01, y + 0.02, 0.22, row_h - 0.04])
        ax_txt.axis("off")
        ax_txt.text(0.0, 0.5, f"\u201c{caption}\u201d", fontsize=8, va="center", ha="left")
        for col, idx in enumerate(topk):
            ax = fig.add_axes([0.24 + col * 0.152, y + 0.03, 0.14, row_h - 0.08])
            ax.imshow(frame(part.iloc[idx]["img_path"], idx == target))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color((0, 0.6, 0) if idx == target else (0.8, 0.1, 0.1))
                spine.set_linewidth(2.0)
            ax.set_title(f"#{col + 1}  {sims[cap_idx, idx]:.2f}", fontsize=7)
    fig.suptitle("Text-to-image retrieval on Flickr30k test (green border = ground truth)", fontsize=9, y=0.985)
    out = os.path.join(bootstrap.FIGURES, "fig_t2i_grid.png")
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return out


def fig_i2t(model, proc, df, n_examples=3, device="cuda"):
    import textwrap

    part = df[df["split"] == "test"].reset_index(drop=True)
    img_feats, texts, cap2img, img2caps = E.build_corpus("test", df)
    img_feats = img_feats.to(device)
    txt_feats = clip_utils.encode_text(model, proc, texts, device=device)
    sims = img_feats @ txt_feats.T

    # Prefer examples where a foreign caption does reach the top-5: they show the
    # model discriminating, unlike the trivially perfect cases.
    picks = []
    for idx in range(len(part)):
        own = set(img2caps[idx].tolist())
        topk = sims[idx].topk(5).indices.tolist()
        if topk[0] in own and any(c not in own for c in topk):
            picks.append(idx)
        if len(picks) >= n_examples:
            break
    if not picks:
        picks = list(range(n_examples))

    fig, axes = plt.subplots(len(picks), 2, figsize=(12, 2.3 * len(picks)), gridspec_kw={"width_ratios": [1, 2.4]})
    for row, idx in enumerate(picks):
        with Image.open(part.iloc[idx]["img_path"]) as im:
            axes[row, 0].imshow(im.convert("RGB"))
        axes[row, 0].axis("off")
        topk = sims[idx].topk(5).indices.tolist()
        own = set(img2caps[idx].tolist())
        lines = []
        for rank, c in enumerate(topk, 1):
            mark = "✓ own    " if c in own else "  other  "
            lines.append(f"{rank}. [{sims[idx, c]:.2f}] {mark} {textwrap.fill(texts[c], 70)}")
        axes[row, 1].axis("off")
        axes[row, 1].text(0.0, 1.0, "\n".join(lines), fontsize=7.2, va="top", family="monospace")
    fig.suptitle("Image-to-text retrieval: top-5 captions for each test image", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(bootstrap.FIGURES, "fig_i2t.png")
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="last4")
    ap.add_argument("--queries", type=int, default=4)
    args = ap.parse_args()
    df = flickr_data.load_annotations()
    model, proc = load_model(args.tag)
    print("wrote", fig_t2i(model, proc, df, args.queries))
    print("wrote", fig_i2t(model, proc, df))


if __name__ == "__main__":
    main()
