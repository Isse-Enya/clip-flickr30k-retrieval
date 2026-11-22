"""Resumable downloader for the Flickr30k + CLIP assets.

Writes into ./data and ./models (relative to this file). Safe to re-run: each
file resumes from its existing byte count via HTTP Range, and finished files are
skipped by size check.

    set HF_ENDPOINT=https://hf-mirror.com
    python download_assets.py
"""

import os
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")

DATASET_REPO = "datasets/nlphuji/flickr30k/resolve/main"
MODEL_REPO = "openai/clip-vit-base-patch32/resolve/main"

MANIFEST = [
    # (remote path, local relative path, expected size in bytes)
    (f"{DATASET_REPO}/flickr30k-images.zip", "data/flickr30k-images.zip", None),
    (f"{DATASET_REPO}/flickr_annotations_30k.csv", "data/flickr_annotations_30k.csv", None),
    (f"{MODEL_REPO}/pytorch_model.bin", "models/clip-vit-base-patch32/pytorch_model.bin", None),
    (f"{MODEL_REPO}/config.json", "models/clip-vit-base-patch32/config.json", None),
    (f"{MODEL_REPO}/preprocessor_config.json", "models/clip-vit-base-patch32/preprocessor_config.json", None),
    (f"{MODEL_REPO}/tokenizer.json", "models/clip-vit-base-patch32/tokenizer.json", None),
    (f"{MODEL_REPO}/tokenizer_config.json", "models/clip-vit-base-patch32/tokenizer_config.json", None),
    (f"{MODEL_REPO}/vocab.json", "models/clip-vit-base-patch32/vocab.json", None),
    (f"{MODEL_REPO}/merges.txt", "models/clip-vit-base-patch32/merges.txt", None),
    (f"{MODEL_REPO}/special_tokens_map.json", "models/clip-vit-base-patch32/special_tokens_map.json", None),
]

CHUNK = 1024 * 1024
RETRIES = 6


def remote_size(url):
    """Content-Length of a remote file, or None when the server omits it."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=30) as r:
        length = r.headers.get("Content-Length")
        return int(length) if length is not None else None


def download(remote, local, expected):
    url = f"{ENDPOINT}/{remote}"
    os.makedirs(os.path.dirname(local), exist_ok=True)

    total = expected or remote_size(url)
    if total is None:
        # Small files served without Content-Length: just refetch whole.
        print(f"[info] no Content-Length for {os.path.basename(local)}, downloading whole")
        have = 0
        if os.path.exists(local):
            os.remove(local)
    else:
        have = os.path.getsize(local) if os.path.exists(local) else 0
        if have == total:
            print(f"[skip] {local}  ({total / 1e6:.1f} MB already complete)")
            return local
        if have > total:
            print(f"[warn] {local} larger than remote, restarting")
            os.remove(local)
            have = 0

    for attempt in range(1, RETRIES + 1):
        try:
            headers = {"User-Agent": "curl/8"}
            if have:
                headers["Range"] = f"bytes={have}-"
            req = urllib.request.Request(url, headers=headers)
            start = time.time()
            with urllib.request.urlopen(req, timeout=60) as r, open(local, "ab") as f:
                if have and r.status != 206:
                    print("[warn] server ignored Range, restarting from 0")
                    f.close()
                    os.remove(local)
                    have = 0
                    continue
                while True:
                    chunk = r.read(CHUNK * 4)
                    if not chunk:
                        break
                    f.write(chunk)
                    have += len(chunk)
                    if have % (200 * CHUNK) < CHUNK * 4:
                        pct = 100 * have / total if total else 0
                        el = max(time.time() - start, 1e-6)
                        print(
                            f"  {os.path.basename(local):28} {have / 1e6:8.1f}/{(total or 0) / 1e6:.1f} MB "
                            f"({pct:5.1f}%)  {have / 1e6 / el:5.1f} MB/s",
                            flush=True,
                        )
            if total is None or have == total:
                print(f"[done] {local}  ({have / 1e6:.1f} MB)")
                return local
            print(f"[retry {attempt}] incomplete {have}/{total}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            print(f"[retry {attempt}] {type(exc).__name__}: {exc}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"failed to fetch {url}")


if __name__ == "__main__":
    print(f"endpoint: {ENDPOINT}")
    t0 = time.time()
    for remote, local_rel, expected in MANIFEST:
        download(remote, os.path.join(ROOT, local_rel), expected)
    print(f"\nall assets ready in {time.time() - t0:.0f}s")
