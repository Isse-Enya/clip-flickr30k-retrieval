"""Extract the Flickr30k image archive and report split statistics.

    python prepare_data.py

Prints the official split sizes from the annotation CSV and verifies every
image referenced by the CSV exists on disk, which is the data-availability
check the assignment asks for before training starts.
"""

import os
import sys
import zipfile

import bootstrap  # noqa: F401  (path setup)

import pandas as pd

ZIP = os.path.join(bootstrap.DATA, "flickr30k-images.zip")
IMAGES = bootstrap.IMAGES


def extract():
    if not os.path.exists(ZIP):
        sys.exit(f"missing archive: {ZIP}")
    os.makedirs(IMAGES, exist_ok=True)
    if len(os.listdir(IMAGES)) >= 31700:
        print(f"[skip] {len(os.listdir(IMAGES))} images already extracted")
        return
    print(f"extracting {ZIP} ...")
    with zipfile.ZipFile(ZIP) as z:
        # The archive also carries __MACOSX AppleDouble stubs; keep only real jpgs.
        names = [
            n
            for n in z.namelist()
            if n.startswith("flickr30k-images/") and n.lower().endswith(".jpg")
        ]
        print(f"  {len(names)} jpg entries")
        for i, name in enumerate(names, 1):
            target = os.path.join(IMAGES, os.path.basename(name))
            if os.path.exists(target):
                continue
            with z.open(name) as src, open(target, "wb") as dst:
                dst.write(src.read())
            if i % 2000 == 0:
                print(f"  {i}/{len(names)}", flush=True)
    print(f"[done] {len(os.listdir(IMAGES))} files in {IMAGES}")


def summarize():
    df = pd.read_csv(bootstrap.ANNOTATIONS)
    print("\n== annotation file ==")
    print("columns:", df.columns.tolist())
    print("rows:", len(df))
    if "split" in df.columns:
        counts = df["split"].value_counts()
        print("splits:", counts.to_dict())
        imgs = df.groupby("split")["image_name"].nunique()
        print("unique images per split:", imgs.to_dict())
    if "raw" in df.columns:
        print("avg caption length (chars):", round(df["raw"].str.len().mean(), 1))
    print("\nhead:")
    print(df.head(3).to_string()[:900])

    missing = 0
    checked = 0
    for name in df["image_name"].nunique():
        checked += 1
        if not os.path.exists(os.path.join(IMAGES, f"{name}.jpg")):
            missing += 1
            if missing <= 5:
                print("  missing:", name)
    print(f"\nimage availability: {checked - missing}/{checked} present, {missing} missing")


if __name__ == "__main__":
    extract()
    summarize()
