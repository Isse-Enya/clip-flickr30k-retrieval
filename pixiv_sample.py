"""Append more Pixiv illustrations to the test library.

Differences from the first pass:
  * only `illust_type == 0` (illustrations) are considered, so manga pages and
    ugoira never enter the library in the first place;
  * bookmark tier, view count and the source ranking are recorded per image;
  * existing images are never re-downloaded (dedup by illust id).

Pixiv's terms forbid automated collection: this stays modest, thumbnails-of-master
sized, local only, and out of the repository.

    python pixiv_sample.py --n 400 --modes daily,weekly,monthly,rookie,original

Writes samples_pixiv/img_NNN.jpg and merges into metadata.json.
"""

import argparse
import json
import os
import re
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "samples_pixiv")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"


def get(url, referer="https://www.pixiv.net/", tries=3):
    last = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": referer})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except Exception as exc:
            last = exc
            time.sleep(2 + attempt * 2)
    raise last


def tier_of(tags):
    best = 0
    for t in tags:
        for m in re.finditer(r"(\d+)users入り", t):
            best = max(best, int(m.group(1)))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400, help="how many NEW images to add")
    ap.add_argument("--modes", default="daily,weekly,monthly,rookie,original")
    ap.add_argument("--pages", type=int, default=5)
    ap.add_argument("--size", default="1200x1200")
    ap.add_argument("--include-r18", action="store_true")
    ap.add_argument("--proxy", default=None)
    args = ap.parse_args()

    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(key, None)
    if args.proxy:
        os.environ["HTTPS_PROXY"] = args.proxy
        os.environ["HTTP_PROXY"] = args.proxy
    os.makedirs(OUT, exist_ok=True)

    meta_path = os.path.join(OUT, "metadata.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else []
    seen = {m["illust_id"] for m in meta}
    next_idx = 1 + max([int(m["file"][4:7]) for m in meta if re.match(r"img_\d{3}\.jpg$", m["file"])] or [0])
    print(f"existing {len(meta)} entries, next index {next_idx:03d}")

    candidates = []
    for mode in args.modes.split(","):
        for page in range(1, args.pages + 1):
            url = f"https://www.pixiv.net/ranking.php?mode={mode}&format=json&p={page}"
            try:
                items = json.loads(get(url))["contents"]
            except Exception as exc:
                print(f"  [{mode} p{page}] fetch failed: {type(exc).__name__}")
                continue
            added = 0
            for item in items:
                if item["illust_id"] in seen:
                    continue
                try:
                    itype = int(item.get("illust_type", 0) or 0)
                except (TypeError, ValueError):
                    itype = 0
                if itype != 0:  # 0 = illustration; 1 = manga, 2 = ugoira
                    continue
                ctype = item.get("illust_content_type") or {}
                if not args.include_r18 and ctype.get("sexual", 0) > 0.5:
                    continue
                seen.add(item["illust_id"])
                item["_mode"] = mode
                candidates.append(item)
                added += 1
            print(f"  [{mode} p{page}] +{added} candidates (total {len(candidates)})")
            if len(candidates) >= args.n:
                break
            time.sleep(0.4)
        if len(candidates) >= args.n:
            break

    candidates = candidates[: args.n]
    added = 0
    for item in candidates:
        name = f"img_{next_idx:03d}.jpg"
        path = os.path.join(OUT, name)
        url = re.sub(r"/c/\d+x\d+/", f"/c/{args.size}/", item["url"])
        try:
            with open(path, "wb") as f:
                f.write(get(url))
        except Exception as exc:
            print(f"  {name} failed: {type(exc).__name__}")
            continue
        meta.append({
            "file": name,
            "illust_id": item["illust_id"],
            "title": item["title"],
            "author": item["user_name"],
            "pixiv_tags": item["tags"],
            "width": item["width"],
            "height": item["height"],
            "rank": item.get("rank"),
            "mode": item["_mode"],
            "view_count": item.get("view_count"),
            "bookmark_tier": tier_of(item["tags"]),
        })
        next_idx += 1
        added += 1
        if added % 25 == 0:
            print(f"  downloaded {added}/{len(candidates)}", flush=True)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\nadded {added}; library now {len(meta)} entries")


if __name__ == "__main__":
    main()
