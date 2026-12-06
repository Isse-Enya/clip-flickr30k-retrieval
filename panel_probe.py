"""Probe: how well does WD14 cope with a multi-panel page?

A manga page is several scenes at once. WD14 was trained on single illustrations,
so this measures the damage directly: tag four images individually, paste them into
a 2x2 "page", tag the page, and compare what survives.

    python panel_probe.py

No manga is downloaded; the composite is a proxy for the real thing.
"""

import csv
import json
import os

import numpy as np

import bootstrap  # noqa: F401  (path setup)

import onnxruntime as ort
from PIL import Image

MODEL_DIR = os.path.join(bootstrap.ROOT, "models", "wd14")
TAGS_JSON = os.path.join(bootstrap.ROOT, "tagged", "user1", "tags.json")
IMAGES = r"D:\Desktop\1"

PANEL = (600, 800)      # each panel
PAGE = (PANEL[0] * 2, PANEL[1] * 2)
PICK = ["IMG_4022.JPG", "IMG_4029.JPG", "IMG_4005.PNG", "IMG_3934.JPG"]


def load_tag_names():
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
    return np.asarray(canvas, dtype=np.float32)[:, :, ::-1][None, ...]


def tag(session, input_name, size, image, names, cats, threshold=0.35):
    probs = session.run(None, {input_name: prep(image, size)})[0][0]
    general, character = [], []
    for i, p in enumerate(probs):
        if p < threshold:
            continue
        if cats[i] == 0:
            general.append((names[i], float(p)))
        elif cats[i] == 4 and p >= 0.85:
            character.append((names[i], float(p)))
    general.sort(key=lambda t: -t[1])
    character.sort(key=lambda t: -t[1])
    return general, character


def main():
    session = ort.InferenceSession(os.path.join(MODEL_DIR, "model.onnx"), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    size = session.get_inputs()[0].shape[2]

    names, cats = load_tag_names()
    with open(TAGS_JSON, encoding="utf-8") as f:
        known = {r["file"]: r for r in json.load(f)}

    # 1) per-image results (recomputed so the comparison is apples-to-apples)
    singles = {}
    page = Image.new("RGB", PAGE, (255, 255, 255))
    for i, name in enumerate(PICK):
        with Image.open(os.path.join(IMAGES, name)) as im:
            im = im.convert("RGB")
            panel = im.copy()
            panel.thumbnail(PANEL, Image.Resampling.LANCZOS)
            x = (i % 2) * PANEL[0] + (PANEL[0] - panel.width) // 2
            y = (i // 2) * PANEL[1] + (PANEL[1] - panel.height) // 2
            page.paste(panel, (x, y))
            g, c = tag(session, input_name, size, im, names, cats)
        singles[name] = (g, c)
        print(f"{name}: chars={[t for t,_ in c][:3]}  top-tags={[t for t,_ in g[:6]]}")

    # 2) the composite page
    g_page, c_page = tag(session, input_name, size, page, names, cats)
    print(f"\ncomposite page: chars={[t for t,_ in c_page][:5]}")
    print(f"                top-tags={[t for t,_ in g_page[:10]]}")

    # 3) what survived
    all_chars = {t for g, c in singles.values() for t, _ in c}
    page_chars = {t for t, _ in c_page}
    print(f"\ncharacters in panels : {len(all_chars)} distinct  {sorted(all_chars)}")
    print(f"characters on page   : {len(page_chars)} distinct  {sorted(page_chars)}")
    print(f"character recall     : {len(all_chars & page_chars)}/{len(all_chars)}"
          f" = {len(all_chars & page_chars) / max(len(all_chars), 1):.0%}")

    page_tags = {t for t, _ in g_page}
    hits = total = 0
    for name, (g, _) in singles.items():
        top = [t for t, _ in g[:8]]
        got = sum(1 for t in top if t in page_tags)
        hits += got
        total += len(top)
    print(f"general-tag recall (top-8 per panel): {hits}/{total} = {hits / max(total,1):.0%}")


if __name__ == "__main__":
    main()
