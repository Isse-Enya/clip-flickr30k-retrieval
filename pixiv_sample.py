"""Download a small sample from the Pixiv monthly ranking for local tagging tests.

Pixiv's terms forbid automated collection, so this is deliberately tiny (24 images),
thumbnail-sized, kept out of the repository, and intended only for eyeballing a
local tagger. Do not redistribute what it downloads.

    python pixiv_sample.py --n 24

Writes samples_pixiv/img_*.jpg plus metadata.json (title, author, artist tags).
"""

import argparse
import json
import os
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "samples_pixiv")
PROXY = os.environ.get("PIXIV_PROXY", "http://127.0.0.1:7897")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"


def get(url, referer="https://www.pixiv.net/"):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": referer})
    with urllib.request.urlopen(req, timeout=40) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--mode", default="monthly")
    args = ap.parse_args()

    os.environ["HTTPS_PROXY"] = PROXY
    os.environ["HTTP_PROXY"] = PROXY
    os.makedirs(OUT, exist_ok=True)

    listing = json.loads(
        get(f"https://www.pixiv.net/ranking.php?mode={args.mode}&format=json")
    )["contents"][: args.n]

    meta = []
    for i, item in enumerate(listing, 1):
        # thumbnails only: the c/480x960 prefix keeps the footprint small
        url = item["url"]
        name = f"img_{i:02d}.jpg"
        path = os.path.join(OUT, name)
        if not os.path.exists(path):
            try:
                data = get(url)
            except Exception as exc:
                print(f"  {name} failed: {type(exc).__name__} {exc}")
                continue
            with open(path, "wb") as f:
                f.write(data)
            time.sleep(0.4)  # be gentle
        meta.append({
            "file": name,
            "illust_id": item["illust_id"],
            "title": item["title"],
            "author": item["user_name"],
            "pixiv_tags": item["tags"],
            "width": item["width"],
            "height": item["height"],
            "rank": item.get("rank"),
        })
        print(f"  {name}  {item['illust_id']}  {item['title'][:40]}")

    with open(os.path.join(OUT, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n{len(meta)} images in {OUT}")


if __name__ == "__main__":
    main()
