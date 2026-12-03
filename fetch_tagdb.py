"""Fetch the Danbooru2021 SQLite dump (tags + per-post tag lists, no images).

    python fetch_tagdb.py

Resumable: re-running continues from the bytes already on disk. 2.0 GB.
"""

import os
import time
import urllib.request

import bootstrap  # noqa: F401  (path setup)

URL = "https://huggingface.co/datasets/KBlueLeaf/Danbooru2021-SQLite/resolve/main/danbooru2021.db"
DST = os.path.join(bootstrap.ROOT, "models", "danbooru2021.db")
PROXY = "http://127.0.0.1:7897"


def head_size():
    req = urllib.request.Request(URL, method="HEAD", headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers["Content-Length"])


def fetch():
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    total = None
    for attempt in range(1, 8):
        for mode in ("proxy", "direct"):
            if mode == "proxy":
                os.environ["HTTPS_PROXY"] = PROXY
                os.environ["HTTP_PROXY"] = PROXY
            else:
                os.environ.pop("HTTPS_PROXY", None)
                os.environ.pop("HTTP_PROXY", None)
            have = os.path.getsize(DST) if os.path.exists(DST) else 0
            if total is None:
                try:
                    total = head_size()
                except Exception:
                    total = None
            if total and have >= total:
                print(f"already complete: {have / 1e9:.2f} GB")
                return DST
            headers = {"User-Agent": "curl/8"}
            if have:
                headers["Range"] = f"bytes={have}-"
            try:
                t0 = time.time()
                req = urllib.request.Request(URL, headers=headers)
                with urllib.request.urlopen(req, timeout=120) as r, open(DST, "ab") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        if have % (100 << 20) < (1 << 20):
                            print(f"  {have / 1e9:5.2f} GB  {have / 1e6 / (time.time() - t0):.1f} MB/s", flush=True)
                got = os.path.getsize(DST)
                print(f"attempt {attempt} {mode}: {got / 1e9:.2f} GB")
                if total and got >= total:
                    return DST
            except Exception as exc:
                print(f"attempt {attempt} {mode}: {type(exc).__name__} at "
                      f"{(os.path.getsize(DST) / 1e9) if os.path.exists(DST) else 0:.2f} GB")
                time.sleep(2)
    raise SystemExit("download failed")


if __name__ == "__main__":
    path = fetch()
    print("saved", path, f"{os.path.getsize(path) / 1e9:.2f} GB")
