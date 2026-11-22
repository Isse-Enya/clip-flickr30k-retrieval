"""Quantitative failure analysis of text-to-image retrieval.

Compares the zero-shot model with a fine-tuned checkpoint on the test split and
breaks Recall@1 down by caption type:

    length      short (<=8 words) / medium (9-13) / long (>=14)
    person      caption mentions a person
    quantity    caption mentions a count ("two", "many", ...)
    scene       caption contains a spatial or scene word ("street", "room", ...)

It also separates gains (zero-shot wrong, fine-tuned right) from regressions
(the opposite) and writes both a table and example regressions.

    python analyze_errors.py --tag u4_s0
"""

import argparse
import json
import os
import re

import numpy as np

import bootstrap  # noqa: F401  (path setup)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import clip_utils
import evaluate as E
import flickr_data

PERSON = re.compile(r"\b(man|men|woman|women|boy|boys|girl|girls|people|person|child|children|kid|kids|guy|guys|lady|ladies|baby|babies)\b", re.I)
QUANTITY = re.compile(r"\b(two|three|four|five|six|seven|eight|nine|ten|several|many|few|couple|group|pair|dozens)\b", re.I)
SCENE = re.compile(r"\b(street|room|beach|park|field|kitchen|store|shop|stage|yard|ground|market|sidewalk|building|house|garden|restaurant|bar|office|station|bridge|river|lake|mountain|forest)\b", re.I)


def load_model(tag=None):
    model, proc = clip_utils.load_clip(bootstrap.CLIP_DIR)
    if tag:
        ckpt = os.path.join(bootstrap.CHECKPOINTS, f"{tag}.pt")
        if os.path.exists(ckpt):
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict({k: v.float().to("cuda") for k, v in state.items()}, strict=False)
            print(f"loaded {ckpt}")
        else:
            print(f"[warn] no checkpoint {ckpt}, using zero-shot")
    return model.eval(), proc


def ranks_for(model, proc, df):
    img_feats, texts, cap2img, img2caps = E.build_corpus("test", df)
    img_feats = img_feats.to("cuda")
    txt_feats = clip_utils.encode_text(model, proc, texts, device="cuda")
    sims = txt_feats @ img_feats.T
    correct = sims.gather(1, cap2img.view(-1, 1).to("cuda"))
    ranks = ((sims > correct).sum(dim=1) + 1).cpu().numpy()
    return ranks, texts, cap2img.numpy(), sims.cpu()


def bucket_stats(ranks, mask):
    n = int(mask.sum())
    if n == 0:
        return None
    return {
        "n": n,
        "R@1": float((ranks[mask] <= 1).mean()),
        "R@5": float((ranks[mask] <= 5).mean()),
        "R@10": float((ranks[mask] <= 10).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="u4_s0")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()

    df = flickr_data.load_annotations()

    zs_model, proc = load_model(None)
    zs_ranks, texts, cap2img, _ = ranks_for(zs_model, proc, df)
    del zs_model
    torch.cuda.empty_cache()

    ft_model, _ = load_model(args.tag)
    ft_ranks, _, _, ft_sims = ranks_for(ft_model, proc, df)

    words = np.array([len(t.split()) for t in texts])
    masks = {
        "short (<=8 words)": words <= 8,
        "medium (9-13)": (words >= 9) & (words <= 13),
        "long (>=14)": words >= 14,
        "mentions a person": np.array([bool(PERSON.search(t)) for t in texts]),
        "mentions a quantity": np.array([bool(QUANTITY.search(t)) for t in texts]),
        "mentions a scene": np.array([bool(SCENE.search(t)) for t in texts]),
    }

    results = {}
    print(f"{'bucket':22} {'n':>6} {'zs R@1':>8} {'ft R@1':>8} {'delta':>7} {'ft R@5':>8}")
    for name, mask in masks.items():
        z = bucket_stats(zs_ranks, mask)
        f = bucket_stats(ft_ranks, mask)
        if z is None or f is None:
            continue
        results[name] = {"zero_shot": z, "fine_tuned": f}
        print(f"{name:22} {z['n']:6d} {z['R@1']:8.3f} {f['R@1']:8.3f} {f['R@1'] - z['R@1']:+7.3f} {f['R@5']:8.3f}")

    gains = np.where((zs_ranks > 1) & (ft_ranks <= 1))[0]
    losses = np.where((zs_ranks <= 1) & (ft_ranks > 1))[0]
    print(f"\ngains (miss -> hit): {len(gains)}   regressions (hit -> miss): {len(losses)}")

    os.makedirs(os.path.join(bootstrap.RESULTS, "analysis"), exist_ok=True)
    payload = {
        "tag": args.tag,
        "buckets": results,
        "overall": {"zero_shot_R@1": float((zs_ranks <= 1).mean()), "fine_tuned_R@1": float((ft_ranks <= 1).mean())},
        "gains": int(len(gains)),
        "regressions": int(len(losses)),
        "regression_examples": [
            {
                "caption": texts[i],
                "zero_shot_rank": int(zs_ranks[i]),
                "fine_tuned_rank": int(ft_ranks[i]),
                "predicted_img": int(ft_sims[i].argmax()),
                "true_img": int(cap2img[i]),
            }
            for i in losses[:20]
        ],
    }
    out = os.path.join(bootstrap.RESULTS, "analysis", "error_buckets.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("saved", out)

    # figure: R@1 per bucket, zero-shot vs fine-tuned
    names = list(results)
    zs_vals = [results[n]["zero_shot"]["R@1"] for n in names]
    ft_vals = [results[n]["fine_tuned"]["R@1"] for n in names]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.barh(y - 0.2, zs_vals, 0.4, label="zero-shot")
    ax.barh(y + 0.2, ft_vals, 0.4, label="fine-tuned")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Recall@1 (t2i)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_path = os.path.join(bootstrap.FIGURES, "fig_error_buckets.png")
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print("saved", fig_path)

    for ex in payload["regression_examples"][: args.examples]:
        print(f"\nregression: “{ex['caption']}”  zs rank {ex['zero_shot_rank']} -> ft rank {ex['fine_tuned_rank']}")


if __name__ == "__main__":
    main()
