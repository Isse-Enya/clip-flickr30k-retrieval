"""Probe remote asset availability and size before downloading anything.

Checks:
  1. Flickr30k dataset files on the HF mirror (or official HF endpoint).
  2. openai/clip-vit-base-patch32 model files.

Usage:
    set HF_ENDPOINT=https://hf-mirror.com
    python probe_assets.py
"""

import json
import os
import urllib.request

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
DATASET = "nlphuji/flickr30k"
MODEL = "openai/clip-vit-base-patch32"


def api(path):
    url = f"{ENDPOINT}/api/{path}"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def list_tree(kind, repo):
    try:
        return api(f"{kind}/{repo}/tree/main")
    except Exception as exc:
        print(f"  !! tree failed for {repo}: {exc}")
        return []


def report(kind, repo):
    print(f"\n== {kind}: {repo} ==")
    items = list_tree(kind, repo)
    total = 0
    for f in items:
        size = f.get("size") or 0
        total += size
        lfs = f.get("lfs") or {}
        if lfs.get("size"):
            size = lfs["size"]
            total = total - (f.get("size") or 0) + size
        print(f"  {size / 1e6:10.1f} MB  {f['type']:5}  {f['path']}")
    print(f"  {'-' * 40}\n  {total / 1e6:10.1f} MB  TOTAL")
    return total


if __name__ == "__main__":
    print(f"HF endpoint: {ENDPOINT}")
    d = report("datasets", DATASET)
    m = report("models", MODEL)
    print(f"\nGrand total to download: {(d + m) / 1e9:.2f} GB")
