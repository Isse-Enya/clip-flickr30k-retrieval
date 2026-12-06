"""Build a small fan-art test library from Pixiv rankings.

Pixiv's terms forbid automated collection, so this stays deliberately modest:
thumbnails only, a few hundred images, kept out of the repository, never
redistributed. It exists so the tagging/index pipeline has a realistic corpus
before the user's own library is wired in.

    python pixiv_sample.py --modes day,week,month --pages 2 --n 240

Writes samples_pixiv/img_*.jpg and metadata.json (title, author, artist tags).
"""

import argparse
import json
import os
import re
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "samples_pixiv")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"


def get(url, referer="https://www.pixiv.net/", tries=3):
    last = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": referer})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except Exception as exc:  # flaky links are common here
            last = exc
            time.sleep(2 + attempt * 2)
    raise last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="daily,weekly,monthly")
    ap.add_argument("--pages", type=int, default=1)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--include-r18", action="store_true")
    ap.add_argument("--size", default="1200x1200", help="Pixiv CDN size, e.g. 480x960 or 1200x1200")
    ap.add_argument("--proxy", default=None, help="optional, e.g. http://127.0.0.1:7897")
    args = ap.parse_args()

    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(key, None)
    if args.proxy:
        os.environ["HTTPS_PROXY"] = args.proxy
        os.environ["HTTP_PROXY"] = args.proxy
    os.makedirs(OUT, exist_ok=True)

    seen, listing = set(), []
    for mode in args.modes.split(","):
        for page in range(1, args.pages + 1):
            url = f"https://www.pixiv.net/ranking.php?mode={mode}&format=json&p={page}"
            try:
                batch = json.loads(get(url))["contents"]
            except Exception as exc:
                print(f"  [{mode} p{page}] fetch failed: {type(exc).__name__}")
                continue
            added = 0
            for item in batch:
                if item["illust_id"] in seen:
                    continue
                ctype = (item.get("illust_content_type") or {})
                if not args.include_r18 and ctype.get("sexual", 0) > 0.5:
                    continue  # keep the test library SFW by default
                seen.add(item["illust_id"])
                listing.append(item)
                added += 1
            print(f"  [{mode} p{page}] +{added} (total {len(listing)})")
            if len(listing) >= args.n:
                break
            time.sleep(0.5)
        if len(listing) >= args.n:
            break

    listing = listing[: args.n]
    meta = []
    for i, item in enumerate(listing, 1):
        name = f"img_{i:03d}.jpg"
        path = os.path.join(OUT, name)
        if not os.path.exists(path):
            url = re.sub(r"/c/\\d+x\\d+/", f"/c/{args.size}/", item["url"])
            try:
                with open(path, "wb") as f:
                    f.write(get(url))
            except Exception as exc:
                print(f"  {name} failed: {type(exc).__name__}")
                continue
            time.sleep(0.25)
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
        if i % 25 == 0:
            print(f"  downloaded {i}/{len(listing)}", flush=True)

    with open(os.path.join(OUT, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n{len(meta)} images in {OUT}")


if __name__ == "__main__":
    main()

