"""Curate the downloaded library: keep illustrations, record a quality tier.

Two signals, both already on disk:
  * WD14's `comic` tag flags manga pages / panel layouts, which are not what we
    want in an illustration library;
  * Pixiv's `Nusers入り` tags record bookmark thresholds, the closest thing to a
    community quality score we can get without an API.

Rejected images are moved into `samples_pixiv/_not_illust/` rather than deleted,
and quality is written to `samples_pixiv/quality.json` so the UI can filter
instead of us throwing data away.

    python curate_library.py
"""

import json
import os
import re
import shutil

import bootstrap  # noqa: F401  (path setup)

LIB = os.path.join(bootstrap.ROOT, "samples_pixiv")
TAGS = os.path.join(bootstrap.ROOT, "tagged", "pixiv_all", "tags.json")
REJECT_DIR = os.path.join(LIB, "_not_illust")


def bookmark_tier(pixiv_tags):
    best = 0
    for tag in pixiv_tags:
        for m in re.finditer(r"(\d+)users入り", tag):
            best = max(best, int(m.group(1)))
    return best


def main():
    meta = {m["file"]: m for m in json.load(open(os.path.join(LIB, "metadata.json"), encoding="utf-8"))}
    records = json.load(open(TAGS, encoding="utf-8"))

    os.makedirs(REJECT_DIR, exist_ok=True)
    quality, moved = {}, []
    for rec in records:
        name = rec["file"]
        general = {t["tag"] for t in rec["general"]}
        info = meta.get(name, {})
        tier = bookmark_tier(info.get("pixiv_tags", []))
        is_comic = "comic" in general
        quality[name] = {"tier": tier, "comic": is_comic}

        if is_comic:
            src = os.path.join(LIB, name)
            if os.path.exists(src):
                shutil.move(src, os.path.join(REJECT_DIR, name))
            moved.append(name)

    with open(os.path.join(LIB, "quality.json"), "w", encoding="utf-8") as f:
        json.dump(quality, f, ensure_ascii=False, indent=2)

    kept = [n for n, q in quality.items() if not q["comic"]]
    tiers = {}
    for n in kept:
        tiers[quality[n]["tier"]] = tiers.get(quality[n]["tier"], 0) + 1

    print(f"moved {len(moved)} manga/panel images -> _not_illust/")
    print(f"kept {len(kept)} illustrations")
    print(f"bookmark tiers among them: {dict(sorted(tiers.items()))}")
    print(f"  >=1000: {sum(1 for n in kept if quality[n]['tier'] >= 1000)}")
    print(f"  >=500 : {sum(1 for n in kept if quality[n]['tier'] >= 500)}")
    print(f"  no tier tag: {sum(1 for n in kept if quality[n]['tier'] == 0)}")


if __name__ == "__main__":
    main()

