"""Shared evaluation path: build the caption corpus for a split and score it.

Used by the zero-shot baseline, the training loop (per-epoch validation) and the
final test evaluation, so all numbers come from one implementation.

    python evaluate.py            # zero-shot baseline on val and test
"""

import json

import torch

import bootstrap  # noqa: F401  (path setup)

import clip_utils
import flickr_data
import retrieval_eval as R

CAPTIONS_PER_IMAGE = 5


def load_cache(split):
    feats = torch.load(f"{bootstrap.RESULTS}/cache/{split}_image_feats.pt").float()
    ids = torch.load(f"{bootstrap.RESULTS}/cache/{split}_image_ids.pt")
    return feats, ids


def build_corpus(split, df=None):
    """Caption list and index tensors, aligned with the cached image order."""
    df = flickr_data.load_annotations() if df is None else df
    feats, ids = load_cache(split)
    part = df.set_index("img_id").loc[ids.tolist()]
    texts, caption_image_index, caption_of_image = [], [], []
    for row_idx, caps in enumerate(part["captions"]):
        caption_of_image.append(list(range(row_idx * CAPTIONS_PER_IMAGE, (row_idx + 1) * CAPTIONS_PER_IMAGE)))
        for cap in caps[:CAPTIONS_PER_IMAGE]:
            texts.append(cap)
            caption_image_index.append(row_idx)
    return (
        feats,
        texts,
        torch.tensor(caption_image_index, dtype=torch.long),
        torch.tensor(caption_of_image, dtype=torch.long),
    )


@torch.no_grad()
def evaluate_split(model, proc, split, df=None, device="cuda"):
    img_feats, texts, cap2img, img2caps = build_corpus(split, df)
    img_feats = img_feats.to(device)
    txt_feats = clip_utils.encode_text(model, proc, texts, device=device)
    t2i = R.text_to_image(img_feats, txt_feats, cap2img.to(device))
    i2t = R.image_to_text(img_feats, txt_feats, img2caps.to(device))
    return R.summarize(t2i, i2t)


def main():
    model, proc = clip_utils.load_clip(bootstrap.CLIP_DIR)
    rows = {}
    for split in ("val", "test"):
        metrics = evaluate_split(model, proc, split)
        rows[split] = metrics
        print(R.format_row(f"zero-shot {split}", metrics))
    out = f"{bootstrap.RECORDS}/zeroshot_baseline.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
