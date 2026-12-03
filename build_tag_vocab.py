"""Extract a working vocabulary from the Danbooru2021 SQLite dump.

The DB has two tables:
    tags     (id, name, category, popularity)   category: 0 general, 1 artist,
                                               3 copyright, 4 character, 5 meta
    entries  (id, md5, ..., rating, tags, ...)  one row per post

We only need the tag side: popularity gives a principled ordering for which tags
are worth translating / aliasing first.

    python build_tag_vocab.py --top-general 500

Writes vocab/top_general.csv, vocab/top_character.csv, vocab/top_copyright.csv.
"""

import argparse
import csv
import os
import sqlite3

import bootstrap  # noqa: F401  (path setup)

DB = os.path.join(bootstrap.ROOT, "models", "danbooru2021.db")
OUT = os.path.join(bootstrap.ROOT, "vocab")


def dump(cur, category, limit, path):
    cur.execute(
        "SELECT name, popularity FROM tags WHERE category=? ORDER BY popularity DESC LIMIT ?",
        (category, limit),
    )
    rows = cur.fetchall()
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tag", "posts"])
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-general", type=int, default=500)
    ap.add_argument("--top-character", type=int, default=200)
    ap.add_argument("--top-copyright", type=int, default=100)
    ap.add_argument("--preview", type=int, default=60)
    args = ap.parse_args()

    if not os.path.exists(DB):
        raise SystemExit(f"missing {DB}; run fetch_tagdb.py first")

    db = sqlite3.connect(DB)
    cur = db.cursor()

    general = dump(cur, 0, args.top_general, os.path.join(OUT, "top_general.csv"))
    character = dump(cur, 4, args.top_character, os.path.join(OUT, "top_character.csv"))
    copyright_ = dump(cur, 3, args.top_copyright, os.path.join(OUT, "top_copyright.csv"))

    print(f"general   {len(general)} -> vocab/top_general.csv")
    print(f"character {len(character)} -> vocab/top_character.csv")
    print(f"copyright {len(copyright_)} -> vocab/top_copyright.csv")

    print(f"\nTop {args.preview} general tags (name: posts):")
    for i in range(0, min(args.preview, len(general)), 4):
        chunk = general[i : i + 4]
        print("  " + " | ".join(f"{n}:{p / 1000:.0f}k" for n, p in chunk))


if __name__ == "__main__":
    main()
