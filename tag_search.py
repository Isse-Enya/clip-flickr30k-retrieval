"""Tag-based image search over a WD14-tagged folder.

Builds an inverted index (tag -> images) from `tags.json` produced by
tag_images.py, resolves Chinese queries through vocab/tag_aliases.csv, and
ranks images by how many query tags they match (then by confidence).

    python tag_search.py --images samples_pixiv --query "戴帽子的 金发"
    python tag_search.py --images samples_pixiv --query "twintails"
    python tag_search.py --images samples_pixiv --list-tags

Matching is a soft AND: images matching every resolved tag come first, then the
ones matching most of them, so a too-specific query still returns something.
"""

import argparse
import csv
import json
import os
import re
from collections import defaultdict

import bootstrap  # noqa: F401  (path setup)

ALIASES = os.path.join(bootstrap.ROOT, "vocab", "tag_aliases.csv")


def load_aliases():
    """tag -> 中文 and 中文 -> tag, for query resolution in either language."""
    zh2tag, tag2zh = {}, {}
    if not os.path.exists(ALIASES):
        return zh2tag, tag2zh
    with open(ALIASES, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            zh2tag[row["zh"]] = row["tag"]
            tag2zh[row["tag"]] = row["zh"]
    return zh2tag, tag2zh


def load_known_tags():
    """Every tag we are willing to recognise, whether or not this library has it."""
    known = set()
    path = os.path.join(bootstrap.ROOT, "vocab", "top_general.csv")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            known |= {row["tag"] for row in csv.DictReader(f)}
    for extra in ("top_character.csv", "top_copyright.csv"):
        p = os.path.join(bootstrap.ROOT, "vocab", extra)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                known |= {row["tag"] for row in csv.DictReader(f)}
    zh2tag, _ = load_aliases()
    known |= set(zh2tag.values())
    return known


def normalize(token, zh2tag):
    """Query token -> a Danbooru tag, or None if we cannot resolve it."""
    t = token.strip().lower()
    if not t:
        return None
    if t in zh2tag:
        return zh2tag[t]
    t = re.sub(r"[\s\-]+", "_", t)
    return t


class TagIndex:
    def __init__(self, records):
        self.per_image = {}
        self.index = defaultdict(set)
        for rec in records:
            name = rec["file"]
            probs = {t["tag"]: t["p"] for t in rec.get("general", [])}
            self.per_image[name] = probs
            for tag in probs:
                self.index[tag].add(name)
        self.vocab = set(self.index)

    def search(self, tags, top=10):
        if not tags:
            return []
        hits = []
        for name, probs in self.per_image.items():
            matched = [t for t in tags if t in probs]
            if not matched:
                continue
            score = len(matched) * 10 + sum(min(probs[t], 0.99) for t in matched) / len(tags)
            hits.append({
                "file": name,
                "matched": matched,
                "missing": [t for t in tags if t not in probs],
                "score": round(score, 3),
                "probs": {t: round(probs[t], 2) for t in matched},
            })
        hits.sort(key=lambda h: (-h["score"], h["file"]))
        return hits[:top]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=os.path.join(bootstrap.ROOT, "samples_pixiv"))
    ap.add_argument("--query", default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--list-tags", action="store_true")
    args = ap.parse_args()

    path = os.path.join(args.images, "tags.json")
    if not os.path.exists(path):
        raise SystemExit(f"no tags.json in {args.images}; run tag_images.py first")
    with open(path, encoding="utf-8") as f:
        records = json.load(f)

    index = TagIndex(records)
    zh2tag, tag2zh = load_aliases()
    known = load_known_tags()

    print(f"{len(records)} images, {len(index.vocab)} distinct tags")
    if args.list_tags:
        for tag in sorted(index.vocab, key=lambda t: -len(index.index[t])):
            label = tag2zh.get(tag, "")
            print(f"  {tag:32} {len(index.index[tag]):3d} imgs   {label}")
        return

    if not args.query:
        raise SystemExit("give --query or --list-tags")

    tokens = [t for t in re.split(r"[\s,，、]+", args.query) if t]
    resolved, missing_here, unresolved = [], [], []
    for tok in tokens:
        tag = normalize(tok, zh2tag)
        if tag in index.vocab:
            resolved.append(tag)
        elif tag in known:
            # understood, but this library has no image with that tag
            missing_here.append(tag)
        else:
            unresolved.append(tok)

    print(f"\nquery: {args.query}")
    print("resolved :", ", ".join(f"{t}({tag2zh.get(t, '')})" if t in tag2zh else t for t in resolved) or "-")
    if missing_here:
        print("no image in this library has:",
              ", ".join(f"{t}({tag2zh.get(t, '')})" if t in tag2zh else t for t in missing_here))
    if unresolved:
        near = [v for v in index.vocab if any(u.lower() in v for u in unresolved)]
        print(f"unknown   : {', '.join(unresolved)}"
              + (f"  (词表里相近的: {', '.join(sorted(near)[:5])})" if near else ""))
    if not resolved:
        print("nothing to search for; try --list-tags")
        return

    for i, hit in enumerate(index.search(resolved, args.top), 1):
        miss = f"  missing={','.join(hit['missing'])}" if hit["missing"] else ""
        print(f"  {i}. {hit['file']:12} score={hit['score']:.2f}  "
              f"matched={','.join(hit['matched'])}{miss}")


if __name__ == "__main__":
    main()
