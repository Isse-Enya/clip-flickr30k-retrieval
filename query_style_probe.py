"""How much does query phrasing cost? Measured on the Flickr30k test split.

The benchmark feeds the model full captions ("A man in a blue shirt is standing
in a garden."), but people type keywords ("man blue shirt garden"). This probe
rewrites the same captions into several user-like styles and re-runs retrieval,
so the cost of not knowing how to phrase is a number rather than a feeling.

    python query_style_probe.py

Styles:
    caption      the dataset sentence (reference)
    keywords     stopwords removed, punctuation stripped
    keywords+pfx "a photo of " + keywords  (the classic CLIP prompt trick)
    first6       first six words only
"""

import re

import bootstrap  # noqa: F401  (path setup)

import torch

import clip_utils
import evaluate as E
import retrieval_eval as R

STOPWORDS = set("""a an the is are was were be been being of in on at to for with and or
but while as by from into over under near behind beside above below up down out off
this that these those his her its their our your my he she it they we you i who whom
which what when where why how not no nor so than then there here has have had do does
did can could would should may might must very too also just some any each every""".split())


def keywords(text):
    words = re.findall(r"[a-z']+", text.lower())
    kept = [w for w in words if w not in STOPWORDS and len(w) > 1]
    return " ".join(kept) if kept else text.lower()


def first6(text):
    return " ".join(text.split()[:6])


STYLES = {
    "caption": lambda t: t,
    "keywords": keywords,
    "keywords+pfx": lambda t: "a photo of " + keywords(t),
    "first6": first6,
}


def run(model, proc, feats, texts, cap2img, style):
    q = [STYLES[style](t) for t in texts]
    txt = clip_utils.encode_text(model, proc, q, device="cuda")
    t2i = R.text_to_image(feats, txt, cap2img.to("cuda"))
    return t2i["R@1"], t2i["R@5"]


def main():
    df = __import__("flickr_data").load_annotations()
    img_feats, texts, cap2img, img2caps = E.build_corpus("test", df)
    feats = img_feats.to("cuda")

    models = {}
    zs, proc = clip_utils.load_clip(bootstrap.CLIP_DIR)
    models["zero-shot"] = zs.eval()

    ft, _ = clip_utils.load_clip(bootstrap.CLIP_DIR)
    ckpt = f"{bootstrap.CHECKPOINTS}/u12q2048_s0.pt"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    ft.load_state_dict({k: v.float().to("cuda") for k, v in state.items()}, strict=False)
    models["fine-tuned"] = ft.eval()

    print(f"{'model':12} " + " ".join(f"{s:>18}" for s in STYLES))
    print(f"{'':12} " + " ".join(f"{'R@1 / R@5':>18}" for _ in STYLES))
    for name, model in models.items():
        cells = []
        for style in STYLES:
            r1, r5 = run(model, proc, feats, texts, cap2img, style)
            cells.append(f"{r1:.3f} / {r5:.3f}")
        print(f"{name:12} " + " ".join(f"{c:>18}" for c in cells))

    print("\nexample transformations:")
    for t in texts[:2]:
        print("  caption     :", t)
        print("  keywords    :", keywords(t))
        print("  keywords+pfx: a photo of " + keywords(t))


if __name__ == "__main__":
    main()
