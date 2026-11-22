"""Measure download throughput against the HF mirror before committing to 5 GB.

Requests a 40 MB byte-range of the Flickr30k image archive and reports MB/s,
then does the same for the CLIP weights.
"""

import os
import time
import urllib.request

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
TARGETS = [
    ("dataset", "datasets/nlphuji/flickr30k/resolve/main/flickr30k-images.zip"),
    ("model", "openai/clip-vit-base-patch32/resolve/main/pytorch_model.bin"),
]
PROBE_BYTES = 40 * 1024 * 1024


def probe(label, path):
    url = f"{ENDPOINT}/{path}"
    req = urllib.request.Request(
        url, headers={"Range": f"bytes=0-{PROBE_BYTES - 1}", "User-Agent": "curl/8"}
    )
    start = time.time()
    got = 0
    with urllib.request.urlopen(req, timeout=60) as r:
        status = r.status
        while got < PROBE_BYTES:
            chunk = r.read(1024 * 256)
            if not chunk:
                break
            got += len(chunk)
    elapsed = max(time.time() - start, 1e-6)
    mb = got / 1e6
    print(f"{label:8} HTTP {status}  {mb:6.1f} MB in {elapsed:5.1f}s  ->  {mb / elapsed:6.2f} MB/s")
    return mb / elapsed


if __name__ == "__main__":
    print(f"endpoint: {ENDPOINT}")
    speeds = [probe(label, path) for label, path in TARGETS]
    best = max(speeds)
    print(f"\nbest {best:.2f} MB/s -> 5.0 GB would take ~{5.0 * 1024 / best / 60:.1f} min")
