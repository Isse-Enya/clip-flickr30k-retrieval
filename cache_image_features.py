"""Encode every Flickr30k image once with the frozen CLIP vision tower.

The visual tower is frozen for every experiment, so its output never changes.
Paying the encoding cost once turns each training epoch into a pure text-side
job, which is what makes the ablations affordable on a laptop GPU.

Outputs (float16, one file per split):
    results/cache/<split>_image_feats.pt   (N, 512) L2-normalized
    results/cache/<split>_image_ids.pt     (N,)    img_id, in the same order

    python cache_image_features.py
"""

import json
import os
import time

import bootstrap  # noqa: F401  (path setup)

import torch
from PIL import Image
from tqdm import tqdm

import clip_utils
import flickr_data

CACHE = os.path.join(bootstrap.RESULTS, "cache")
BATCH = 128


def cache_split(model, proc, part, split, device="cuda"):
    os.makedirs(CACHE, exist_ok=True)
    feat_path = os.path.join(CACHE, f"{split}_image_feats.pt")
    id_path = os.path.join(CACHE, f"{split}_image_ids.pt")
    if os.path.exists(feat_path) and os.path.exists(id_path):
        feats = torch.load(feat_path)
        if feats.shape[0] == len(part):
            print(f"[skip] {split}: {tuple(feats.shape)} already cached")
            return feats, torch.load(id_path)

    feats, ids = [], []
    t0 = time.time()
    for i in tqdm(range(0, len(part), BATCH), desc=f"{split}", leave=False):
        rows = part.iloc[i : i + BATCH]
        images = []
        for path in rows["img_path"]:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
        feats.append(clip_utils.encode_images(model, proc, images, device=device).half().cpu())
        ids.append(torch.tensor(rows["img_id"].values, dtype=torch.long))
    feats = torch.cat(feats)
    ids = torch.cat(ids)
    torch.save(feats, feat_path)
    torch.save(ids, id_path)
    speed = len(part) / max(time.time() - t0, 1e-6)
    print(f"[done] {split}: {tuple(feats.shape)}  {speed:.0f} img/s")
    return feats, ids


def main():
    df = flickr_data.stats(flickr_data.load_annotations())
    model, proc = clip_utils.load_clip(bootstrap.CLIP_DIR)
    meta = {"model": "openai/clip-vit-base-patch32", "dtype": "float16", "normalized": True}
    for name, part in flickr_data.split_items(df):
        cache_split(model, proc, part, name)
    with open(os.path.join(CACHE, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\ncache dir: {CACHE}")


if __name__ == "__main__":
    main()
