"""Evaluation for multi-view galleries: similarity is max-pooled over views.

Matches the training objective, where an image's score for a caption is the best
score among its views. Kept separate from evaluate.py so the single-view path used
for the reported 0.727 stays untouched.
"""

import torch

import bootstrap  # noqa: F401  (path setup)

import clip_utils
import flickr_data
import retrieval_eval as R
import variants

CAPTIONS_PER_IMAGE = 5


def build_corpus(split, ids):
    """Caption list aligned with the cached image order given by `ids`."""
    df = flickr_data.load_annotations()
    part = df.set_index("img_id").loc[ids.tolist()]
    texts, cap2img, img2caps = [], [], []
    for row_idx, caps in enumerate(part["captions"]):
        img2caps.append(list(range(row_idx * CAPTIONS_PER_IMAGE, (row_idx + 1) * CAPTIONS_PER_IMAGE)))
        for cap in list(caps)[:CAPTIONS_PER_IMAGE]:
            texts.append(cap)
            cap2img.append(row_idx)
    return (
        texts,
        torch.tensor(cap2img, dtype=torch.long),
        torch.tensor(img2caps, dtype=torch.long),
    )


@torch.no_grad()
def evaluate_split(model, proc, split, variant, device="cuda"):
    blob_feats, ids = variants.load_cached(split, variant)
    feats = blob_feats.float().to(device)  # (N, V, D)
    texts, cap2img, img2caps = build_corpus(split, ids)
    txt = clip_utils.encode_text(model, proc, texts, device=device)

    # (M, N, V) -> best view per (caption, image) pair
    sims = torch.einsum("md,nvd->mnv", txt, feats).max(dim=-1).values

    cap2img = cap2img.to(device)
    correct = sims.gather(1, cap2img.view(-1, 1))
    ranks_t2i = (sims > correct).sum(dim=1) + 1

    img2caps = img2caps.to(device)
    own = sims.T.gather(1, img2caps)
    best = own.max(dim=1).values
    ranks_i2t = (sims.T > best.unsqueeze(1)).sum(dim=1) + 1

    t2i = {f"R@{k}": (ranks_t2i <= k).float().mean().item() for k in (1, 5, 10)}
    t2i["MedR"] = ranks_t2i.float().median().item()
    i2t = {f"R@{k}": (ranks_i2t <= k).float().mean().item() for k in (1, 5, 10)}
    i2t["MedR"] = ranks_i2t.float().median().item()
    return R.summarize(t2i, i2t)
