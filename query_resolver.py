"""Resolve Chinese (or English) queries into Danbooru tags, compositionally.

A flat alias table cannot cover this vocabulary: Danbooru builds tags by
combining a modifier with a garment, e.g. `white_thighhighs`, `black_pantyhose`,
`grey_thighhighs`. Chinese users say 白丝 / 黑丝 / 灰丝, so the resolver splits a
query into morphemes and reassembles candidate tags.

Resolution order for one token:
    1. exact hit in the alias table            ("双马尾" -> twintails)
    2. exact tag name after normalisation      ("white_thighhighs")
    3. colour + garment composition            ("白丝"  -> white_thighhighs ...)
    4. bare garment match                      ("丝"    -> every *thighhigh* tag)

Unresolved tokens come back with suggestions so the UI can say "did you mean".
"""

import csv
import os
import re

import bootstrap  # noqa: F401  (path setup)

ALIASES = os.path.join(bootstrap.ROOT, "vocab", "tag_aliases.csv")

COLORS = {
    "白": "white", "黑": "black", "红": "red", "蓝": "blue", "黄": "yellow",
    "绿": "green", "紫": "purple", "粉": "pink", "棕": "brown", "褐": "brown",
    "灰": "grey", "银": "silver", "金": "blonde", "橙": "orange", "彩": "multicolored",
}

# Chinese noun -> English substrings that appear in the corresponding tag names.
NOUNS = {
    "丝袜": ["thighhigh", "pantyhose", "stocking", "legwear"],
    "丝": ["thighhigh", "pantyhose", "stocking", "legwear"],
    "袜": ["thighhigh", "socks", "pantyhose", "stocking", "legwear"],
    "过膝袜": ["thighhigh"],
    "长袜": ["thighhigh", "pantyhose"],
    "短袜": ["socks"],
    "裙": ["skirt"],
    "连衣裙": ["dress"],
    "衬衫": ["shirt"],
    "制服": ["uniform"],
    "泳装": ["swimsuit", "bikini"],
    "比基尼": ["bikini"],
    "手套": ["gloves"],
    "项圈": ["choker"],
    "耳环": ["earrings"],
    "发饰": ["hair_ornament"],
    "发带": ["hairband", "hair_ribbon"],
    "帽子": ["hat", "cap"],
    "靴": ["boots"],
    "鞋": ["shoes"],
    "领带": ["necktie"],
    "内裤": ["panties"],
    "内衣": ["underwear", "bra"],
    "外套": ["jacket", "coat"],
    "卫衣": ["hoodie"],
    "和服": ["kimono", "japanese_clothes"],
    "浴衣": ["yukata"],
    "女仆": ["maid"],
    "双马尾": ["twintails"],
    "马尾": ["ponytail"],
    "麻花辫": ["braid"],
    "呆毛": ["ahoge"],
    "刘海": ["bangs"],
    "短发": ["short_hair"],
    "长发": ["long_hair"],
    "卷发": ["curly_hair"],
    "丸子头": ["hair_bun"],
    "兽耳": ["animal_ears"],
    "猫耳": ["cat_ears"],
    "狐耳": ["fox_ears"],
    "尾巴": ["tail"],
    "翅膀": ["wings"],
    "角": ["horns"],
    "虎牙": ["fang"],
    "瞳": ["eyes"],
    "眼睛": ["eyes"],
    "笑": ["smile"],
    "脸红": ["blush"],
    "哭": ["crying", "tears"],
    "站": ["standing"],
    "坐": ["sitting"],
    "躺": ["lying"],
    "泳池": ["pool"],
    "海": ["beach", "ocean"],
    "天空": ["sky"],
    "校服": ["school_uniform", "serafuku"],
    "水手服": ["serafuku"],
}


def load_aliases():
    zh2tag = {}
    if os.path.exists(ALIASES):
        with open(ALIASES, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                zh2tag[row["zh"]] = row["tag"]
    return zh2tag


def normalize_token(tok):
    return re.sub(r"[\s\-]+", "_", tok.strip().lower())


def resolve_token(tok, zh2tag, vocab):
    """-> (tags, how) where tags may be several candidates for a composed query."""
    tok = tok.strip()
    if not tok:
        return [], None
    if tok in zh2tag:                       # 1. curated alias
        return [zh2tag[tok]], "alias"
    norm = normalize_token(tok)
    if norm in vocab:                       # 2. already an English tag
        return [norm], "tag"

    # 3/4. decompose: does the token contain a known noun (and maybe a colour)?
    colour = next((en for zh, en in COLORS.items() if zh in tok), None)
    if tok in COLORS:                       # bare colour: every tag of that colour
        hits = [t for t in vocab if t.startswith(colour + "_")]
        return hits, "color"
    nouns = [(zh, roots) for zh, roots in NOUNS.items() if zh in tok]
    if nouns:
        # prefer the longest noun match so 过膝袜 beats 袜
        nouns.sort(key=lambda kv: -len(kv[0]))
        roots = nouns[0][1]
        hits = [t for t in vocab if any(r in t for r in roots)]
        if colour:
            coloured = [t for t in hits if t.startswith(colour + "_") or f"_{colour}_" in t]
            if coloured:
                return coloured, "composed"
        return hits, "noun"
    return [], None


def resolve(query, vocab, zh2tag=None, max_per_token=8):
    """Query string -> {tokens: [...], unresolved: [...], suggestions: [...]}"""
    zh2tag = zh2tag or load_aliases()
    vocab = set(vocab)
    resolved, unresolved, suggestions = [], [], []
    for tok in re.split(r"[\s,，、]+", query.strip()):
        if not tok:
            continue
        tags, how = resolve_token(tok, zh2tag, vocab)
        if tags:
            resolved.append({"token": tok, "tags": tags[:max_per_token], "how": how})
        else:
            near = [t for t in vocab if any(part and part in t for part in (tok, normalize_token(tok)))]
            unresolved.append(tok)
            suggestions.extend(near[:5])
    return {"resolved": resolved, "unresolved": unresolved, "suggestions": sorted(set(suggestions))[:8]}
