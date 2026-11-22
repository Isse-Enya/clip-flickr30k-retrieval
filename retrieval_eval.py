"""Retrieval metrics for Flickr30k.

Protocol (the standard one for this benchmark):
  text -> image : every caption is a query, success if its own image is in top-k.
  image -> text : every image is a query against all captions of the split,
                  success if any of its own captions is in top-k.

Recall@k and the median rank (MedR) are reported for both directions.
"""

import torch


def text_to_image(image_feats, text_feats, caption_image_index, ks=(1, 5, 10)):
    """caption_image_index[i] = index of the image that caption i belongs to."""
    sims = text_feats @ image_feats.T
    correct = sims.gather(1, caption_image_index.view(-1, 1))
    ranks = (sims > correct).sum(dim=1) + 1
    out = {f"R@{k}": (ranks <= k).float().mean().item() for k in ks}
    out["MedR"] = ranks.float().median().item()
    return out


def image_to_text(image_feats, text_feats, caption_of_image, ks=(1, 5, 10)):
    """caption_of_image: (N_img, C) indices of each image's own captions."""
    sims = image_feats @ text_feats.T
    own = sims.gather(1, caption_of_image)
    best_own = own.max(dim=1).values
    # number of captions from *other* images that outscore the best own caption
    ranks = (sims > best_own.unsqueeze(1)).sum(dim=1) + 1
    out = {f"R@{k}": (ranks <= k).float().mean().item() for k in ks}
    out["MedR"] = ranks.float().median().item()
    return out


def summarize(t2i, i2t):
    return {
        "t2i_R@1": t2i["R@1"], "t2i_R@5": t2i["R@5"], "t2i_R@10": t2i["R@10"], "t2i_MedR": t2i["MedR"],
        "i2t_R@1": i2t["R@1"], "i2t_R@5": i2t["R@5"], "i2t_R@10": i2t["R@10"], "i2t_MedR": i2t["MedR"],
    }


def format_row(name, m):
    return (
        f"{name:22} t2i {m['t2i_R@1']:.3f}/{m['t2i_R@5']:.3f}/{m['t2i_R@10']:.3f} "
        f"(MedR {m['t2i_MedR']:.0f})   i2t {m['i2t_R@1']:.3f}/{m['i2t_R@5']:.3f}/{m['i2t_R@10']:.3f} "
        f"(MedR {m['i2t_MedR']:.0f})"
    )
