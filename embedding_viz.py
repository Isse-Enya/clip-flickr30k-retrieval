"""Embedding-space analysis: alignment before vs after text-side fine-tuning.

Two things are easy to conflate, so both are reported:

  * absolute similarity  mean cosine of matched (image, caption) pairs. Contrastive
    training can *lower* this while improving retrieval, because the loss only cares
    about the margin over negatives.
  * separation           mean cosine of matched pairs minus mean cosine of random
    pairs. This is what actually drives Recall@k.

t-SNE panels are fitted independently per model, so distances between panels are
not comparable; the numbers in the titles are computed in the 512-d space.

    python embedding_viz.py --tag u4_s0 --pairs 250
"""

import argparse
import os

import numpy as np

import bootstrap  # noqa: F401  (path setup)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.manifold import TSNE

import clip_utils
import evaluate as E
import flickr_data


def load_model(tag=None):
    model, proc = clip_utils.load_clip(bootstrap.CLIP_DIR)
    if tag:
        ckpt = os.path.join(bootstrap.CHECKPOINTS, f"{tag}.pt")
        if os.path.exists(ckpt):
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict({k: v.float().to("cuda") for k, v in state.items()}, strict=False)
    return model.eval(), proc


def embeddings(model, proc, img_feats, texts):
    feats_img = img_feats.float().to("cuda")
    feats_txt = clip_utils.encode_text(model, proc, texts, device="cuda")
    return feats_img.cpu().numpy(), feats_txt.cpu().numpy()


def stats(img, txt):
    pos = (img * txt).sum(1)
    sims = img @ txt.T
    off = sims[~np.eye(len(img), dtype=bool)]
    return pos, float(pos.mean()), float(off.mean())


def tsne_panel(ax, img, txt, title):
    joint = np.concatenate([img, txt], axis=0)
    proj = TSNE(n_components=2, perplexity=30, init="pca", random_state=0, learning_rate="auto").fit_transform(joint)
    pi, pt = proj[: len(img)], proj[len(img) :]
    for a, b in zip(pi, pt):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="grey", lw=0.25, alpha=0.35, zorder=1)
    ax.scatter(pi[:, 0], pi[:, 1], s=10, c="#1f77b4", label="image", zorder=2)
    ax.scatter(pt[:, 0], pt[:, 1], s=10, c="#ff7f0e", marker="^", label="caption", zorder=2)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=7, loc="upper right")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="u4_s0")
    ap.add_argument("--pairs", type=int, default=250)
    args = ap.parse_args()

    df = flickr_data.load_annotations()
    img_feats, texts, cap2img, _ = E.build_corpus("test", df)
    rng = np.random.default_rng(0)
    picks = np.sort(rng.choice(len(img_feats), size=min(args.pairs, len(img_feats)), replace=False))
    sub_img = img_feats[picks]
    sub_txt = [texts[i * 5] for i in picks]

    zs_model, proc = load_model(None)
    zs_img, zs_txt = embeddings(zs_model, proc, sub_img, sub_txt)
    del zs_model
    torch.cuda.empty_cache()

    ft_model, _ = load_model(args.tag)
    ft_img, ft_txt = embeddings(ft_model, proc, sub_img, sub_txt)

    pos_zs, mean_zs, neg_zs = stats(zs_img, zs_txt)
    pos_ft, mean_ft, neg_ft = stats(ft_img, ft_txt)
    print(f"matched cosine : zero-shot {mean_zs:.4f} -> fine-tuned {mean_ft:.4f}")
    print(f"random  cosine : zero-shot {neg_zs:.4f} -> fine-tuned {neg_ft:.4f}")
    print(f"margin         : zero-shot {mean_zs - neg_zs:+.4f} -> fine-tuned {mean_ft - neg_ft:+.4f}")

    fig = plt.figure(figsize=(13.5, 4.3))
    ax1 = fig.add_axes([0.03, 0.08, 0.27, 0.78])
    ax2 = fig.add_axes([0.33, 0.08, 0.27, 0.78])
    ax3 = fig.add_axes([0.66, 0.14, 0.32, 0.70])
    tsne_panel(ax1, zs_img, zs_txt, f"zero-shot  (matched cos {mean_zs:.3f})")
    tsne_panel(ax2, ft_img, ft_txt, f"fine-tuned {args.tag}  (matched cos {mean_ft:.3f})")

    bins = np.linspace(0, 0.7, 60)
    ax3.hist(pos_zs, bins=bins, alpha=0.55, label=f"zero-shot, matched (μ={mean_zs:.3f})", density=True)
    ax3.hist(pos_ft, bins=bins, alpha=0.55, label=f"fine-tuned, matched (μ={mean_ft:.3f})", density=True)
    ax3.axvline(neg_zs, ls="--", lw=1, color="#1f77b4", label=f"zero-shot, random (μ={neg_zs:.3f})")
    ax3.axvline(neg_ft, ls="--", lw=1, color="#ff7f0e", label=f"fine-tuned, random (μ={neg_ft:.3f})")
    ax3.set_xlabel("cosine similarity")
    ax3.set_ylabel("density")
    ax3.set_title(
        f"margin {mean_zs - neg_zs:+.3f} -> {mean_ft - neg_ft:+.3f}", fontsize=9
    )
    ax3.legend(fontsize=6.5)
    ax3.grid(alpha=0.25)

    fig.suptitle("Embedding geometry (t-SNE panels are fitted independently; numbers are 512-d)", fontsize=9)
    out = os.path.join(bootstrap.FIGURES, "fig_embedding_tsne.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
