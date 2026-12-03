"""Build the Chinese alias table from the Danbooru vocabulary.

The tag set is English snake_case; people search in Chinese. This maps the
high-frequency tags to Chinese so a query like "双马尾" resolves to `twintails`.

Aliases are ordered by Danbooru popularity, so the most useful ones come first.
Unmapped tags stay searchable under their English name.

    python build_aliases.py

Writes vocab/tag_aliases.csv (tag, zh, category, posts).
"""

import csv
import os

import bootstrap  # noqa: F401  (path setup)

VOCAB = os.path.join(bootstrap.ROOT, "vocab")

# --- general tags: the 160 most frequent on Danbooru -------------------------
ZH_GENERAL = {
    "1girl": "一个女孩", "solo": "单人", "long_hair": "长发", "breasts": "胸部",
    "blush": "脸红", "looking_at_viewer": "看向观者", "smile": "微笑", "short_hair": "短发",
    "open_mouth": "张嘴", "bangs": "刘海", "blue_eyes": "蓝眼", "multiple_girls": "多个女孩",
    "blonde_hair": "金发", "skirt": "裙子", "brown_hair": "棕发", "large_breasts": "巨乳",
    "simple_background": "简单背景", "black_hair": "黑发", "thighhighs": "过膝袜", "hat": "帽子",
    "hair_ornament": "发饰", "eyebrows_visible_through_hair": "刘海透眉", "red_eyes": "红眼",
    "gloves": "手套", "shirt": "衬衫", "1boy": "一个男孩", "ribbon": "缎带", "dress": "连衣裙",
    "white_background": "白背景", "long_sleeves": "长袖", "bow": "蝴蝶结", "2girls": "两个女孩",
    "navel": "肚脐", "brown_eyes": "棕眼", "twintails": "双马尾", "cleavage": "乳沟",
    "animal_ears": "兽耳", "underwear": "内衣", "medium_breasts": "中等胸围",
    "bare_shoulders": "露肩", "holding": "手持物", "sitting": "坐", "school_uniform": "校服",
    "very_long_hair": "超长发", "hair_between_eyes": "眼前碎发", "green_eyes": "绿眼",
    "jewelry": "首饰", "nipples": "乳头", "blue_hair": "蓝发", "panties": "内裤",
    "monochrome": "单色", "purple_eyes": "紫眼", "standing": "站", "closed_mouth": "闭嘴",
    "collarbone": "锁骨", "black_legwear": "黑色腿袜", "hair_ribbon": "发带", "swimsuit": "泳装",
    "closed_eyes": "闭眼", "comic": "漫画分格", "tail": "尾巴", "weapon": "武器",
    "ponytail": "马尾", "yellow_eyes": "黄眼", "purple_hair": "紫发", "jacket": "夹克",
    "ass": "臀部", "full_body": "全身", "greyscale": "灰度", "pink_hair": "粉发",
    "flower": "花", "silver_hair": "银发", "braid": "麻花辫", "hair_bow": "发结",
    "ahoge": "呆毛", ":d": "吐舌笑", "upper_body": "上半身", "short_sleeves": "短袖",
    "pantyhose": "连裤袜", "heart": "爱心", "bikini": "比基尼", "white_shirt": "白衬衫",
    "nude": "全裸", "hairband": "发箍", "pleated_skirt": "百褶裙", "boots": "靴子",
    "red_hair": "红发", "hetero": "异性", "male_focus": "男性为主", "sweat": "汗",
    "small_breasts": "贫乳", "sidelocks": "鬓发", "lying": "躺", "cowboy_shot": "七分身构图",
    "detached_sleeves": "分离袖", "japanese_clothes": "和风服饰", "one_eye_closed": "单眼闭",
    "food": "食物", "white_hair": "白发", "earrings": "耳环", "thighs": "大腿",
    "green_hair": "绿发", "censored": "打码", "wings": "翅膀", "glasses": "眼镜",
    "multiple_boys": "多个男孩", "white_legwear": "白色腿袜", "serafuku": "水手服",
    "frills": "荷叶边", "shoes": "鞋子", "sky": "天空", "necktie": "领带",
    "parted_lips": "微张嘴", "barefoot": "赤脚", "open_clothes": "敞开衣物",
    "multicolored_hair": "多色头发", "penis": "男性器", "outdoors": "户外", "horns": "角",
    "pussy": "女性器", "shorts": "短裤", "day": "白天", "solo_focus": "单人特写",
    "elbow_gloves": "长手套", "striped": "条纹", "alternate_costume": "换装",
    "sleeveless": "无袖", "choker": "颈圈", "tongue": "舌头", "hairclip": "发夹",
    "pointy_ears": "尖耳", "fang": "虎牙", "midriff": "露腰", "teeth": "牙齿",
    "sword": "剑", "looking_back": "回头看", "tears": "眼泪", "shiny": "光泽感",
    "black_gloves": "黑手套", "belt": "腰带", "3girls": "三个女孩", "puffy_sleeves": "泡泡袖",
    "cloud": "云", "cat_ears": "猫耳", "artist_name": "画师署名", "white_gloves": "白手套",
    "cum": "精液", "hair_flower": "头花", "spread_legs": "张开腿", "miniskirt": "迷你裙",
    "pants": "长裤", "signature": "签名", "dark_skin": "褐肤/黑皮", "2boys": "两个男孩",
    "fingerless_gloves": "露指手套", "on_back": "仰卧", "pink_eyes": "粉眼",
    "sex": "性行为", "indoors": "室内",
}

# --- characters: the most common ones people actually search by --------------
ZH_CHARACTER = {
    "hatsune_miku": "初音未来", "hakurei_reimu": "博丽灵梦", "kirisame_marisa": "雾雨魔理沙",
    "remilia_scarlet": "蕾米莉亚", "izayoi_sakuya": "十六夜咲夜", "flandre_scarlet": "芙兰朵露",
    "kochiya_sanae": "东风谷早苗", "alice_margatroid": "爱丽丝", "patchouli_knowledge": "帕秋莉",
    "artoria_pendragon_(fate)": "阿尔托莉雅", "cirno": "琪露诺", "admiral_(kancolle)": "提督",
}

# --- franchises --------------------------------------------------------------
ZH_COPYRIGHT = {
    "touhou": "东方Project", "original": "原创", "kantai_collection": "舰队Collection",
    "fate_(series)": "Fate系列", "fate/grand_order": "FGO", "idolmaster": "偶像大师",
    "pokemon": "宝可梦", "vocaloid": "VOCALOID", "azur_lane": "碧蓝航线",
    "mahou_shoujo_madoka_magica": "魔法少女小圆", "idolmaster_cinderella_girls": "偶像大师灰姑娘",
}


def load(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["tag"]] = int(r["posts"])
    return rows


def main():
    general = load(os.path.join(VOCAB, "top_general.csv"))
    character = load(os.path.join(VOCAB, "top_character.csv"))
    copyright_ = load(os.path.join(VOCAB, "top_copyright.csv"))

    out = []
    for mapping, table, cat in ((ZH_GENERAL, general, "general"),
                                (ZH_CHARACTER, character, "character"),
                                (ZH_COPYRIGHT, copyright_, "copyright")):
        for tag, zh in mapping.items():
            out.append({"tag": tag, "zh": zh, "category": cat, "posts": table.get(tag, 0)})
    out.sort(key=lambda r: -r["posts"])

    dst = os.path.join(VOCAB, "tag_aliases.csv")
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["tag", "zh", "category", "posts"])
        w.writeheader()
        w.writerows(out)

    mapped = len(ZH_GENERAL)
    coverage = sum(1 for t in list(general)[: mapped] if t in ZH_GENERAL) / max(mapped, 1)
    print(f"aliases: {len(out)} rows -> {dst}")
    print(f"top-{mapped} general tags translated: {coverage:.0%}")
    print(f"total tagged posts covered by aliases: "
          f"{sum(r['posts'] for r in out if r['category'] == 'general') / 1e6:.1f}M")
    print("sample:", ", ".join(f"{r['zh']}={r['tag']}" for r in out[:6]))


if __name__ == "__main__":
    main()
