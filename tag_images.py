"""Run a WD14 anime tagger over a folder of images.

WD14 models are trained on Danbooru tags, so they speak the vocabulary that
actually matters for fan art (twintails, serafuku, ahoge ...) instead of CLIP's
general-purpose English.

    python tag_images.py --images samples_pixiv --threshold 0.35

Preprocessing follows the model card: pad to a square with white, resize to 448,
convert RGB->BGR, keep 0-255 scale (no mean/std normalisation).

Outputs printed per image plus samples_pixiv/tags.json.
"""

import argparse
import csv
import json
import os

import numpy as np

import bootstrap  # noqa: F401  (path setup)

import onnxruntime as ort
from PIL import Image

MODEL_DIR = os.path.join(bootstrap.ROOT, "models", "wd14")
CATEGORY = {0: "general", 4: "character", 9: "rating"}
DEFAULT_THRESHOLDS = {"general": 0.35, "character": 0.85, "rating": 0.5}


def load_tags():
    names, cats = [], []
    with open(os.path.join(MODEL_DIR, "selected_tags.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            names.append(row["name"])
            cats.append(int(row["category"]))
    return names, cats


def prep(image, size):
    image = image.convert("RGB")
    w, h = image.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    canvas = canvas.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(canvas, dtype=np.float32)[:, :, ::-1]  # RGB -> BGR
    return arr[None, ...]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=os.path.join(bootstrap.ROOT, "samples_pixiv"))
    ap.add_argument("--out", default=None, help="where to write tags.json (default: inside --images)")
    ap.add_argument("--threshold", type=float, default=None, help="override every category threshold")
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    session = ort.InferenceSession(os.path.join(MODEL_DIR, "model.onnx"),
                                   providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    shape = session.get_inputs()[0].shape
    size = shape[2] if isinstance(shape[2], int) else 448

    names, cats = load_tags()
    thresholds = {k: (args.threshold if args.threshold else v) for k, v in DEFAULT_THRESHOLDS.items()}

    files = sorted(f for f in os.listdir(args.images)
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    meta_path = os.path.join(args.images, "metadata.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = {m["file"]: m for m in json.load(f)}
    out_dir = args.out or args.images

    out = []
    skipped = []
    for name in files:
        try:
            with Image.open(os.path.join(args.images, name)) as im:
                probs = session.run(None, {input_name: prep(im, size)})[0][0]
        except Exception as exc:
            skipped.append(name)
            print(f"  [skip] {name}: {type(exc).__name__}", flush=True)
            continue

        hits = {"general": [], "character": [], "rating": []}
        for idx, p in enumerate(probs):
            cat = CATEGORY.get(cats[idx])
            if cat and p >= thresholds[cat]:
                hits[cat].append((names[idx], float(p)))
        for k in hits:
            hits[k].sort(key=lambda t: -t[1])

        info = meta.get(name, {})
        print(f"\n{name}  ({info.get('title', '')[:36]})")
        print("  tags      :", ", ".join(t for t, _ in hits["general"][: args.top]))
        if hits["character"]:
            print("  characters:", ", ".join(f"{t}({p:.2f})" for t, p in hits["character"][:4]))
        print("  rating    :", ", ".join(f"{t}({p:.2f})" for t, p in hits["rating"]))
        if info.get("pixiv_tags"):
            print("  pixiv says:", ", ".join(info["pixiv_tags"][:8]))

        out.append({
            "file": name,
            "general": [{"tag": t, "p": round(p, 3)} for t, p in hits["general"]],
            "character": [{"tag": t, "p": round(p, 3)} for t, p in hits["character"]],
            "rating": [{"tag": t, "p": round(p, 3)} for t, p in hits["rating"]],
            "pixiv_tags": info.get("pixiv_tags", []),
        })

    dst = os.path.join(out_dir, "tags.json")
    os.makedirs(out_dir, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n{len(out)} images tagged -> {dst}" + (f"  ({len(skipped)} unreadable skipped)" if skipped else ""))


if __name__ == "__main__":
    main()
