"""Flickr30k loading: official split parsing and caption batching.

The annotation file (flickr_annotations_30k.csv) has one row per image:
    raw       a JSON list of 5 captions
    split     official 'train' / 'val' / 'test' assignment
    filename  e.g. '1000092795.jpg'

Splits are used as published (29,000 / 1,014 / 1,000 images). Every caption of an
image stays inside that image's split, so there is no cross-split leakage.
"""

import json
import os

import bootstrap  # noqa: F401  (path setup)

import pandas as pd


def load_annotations(path=None):
    path = path or bootstrap.ANNOTATIONS
    df = pd.read_csv(path)
    df["captions"] = df["raw"].apply(json.loads)
    df["img_path"] = df["filename"].apply(lambda f: os.path.join(bootstrap.IMAGES, f))
    return df


def split_frames(df):
    return {name: df[df["split"] == name].reset_index(drop=True) for name in ("train", "val", "test")}


def stats(df):
    print("== Flickr30k (official split) ==")
    for name, part in split_items(df):
        n_cap = int(part["captions"].apply(len).sum())
        print(f"  {name:5} images {len(part):6d}  captions {n_cap:6d}")
    lengths = df["captions"].apply(lambda cs: [len(c.split()) for c in cs])
    flat = [n for row in lengths for n in row]
    mean = sum(flat) / len(flat)
    print(f"  caption words: mean {mean:.1f}  min {min(flat)}  max {max(flat)}")
    return df


def split_items(df):
    for name in ("train", "val", "test"):
        yield name, df[df["split"] == name]


if __name__ == "__main__":
    stats(load_annotations())
