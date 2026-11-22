"""Alternative image preprocessings, each producing one or more 224x224 views.

The default CLIP pipeline squashes the short edge to 224 and centre-crops, which
throws away the sides of most Flickr30k images (median aspect ratio 1.49, so ~33%
of the width is dropped). This module provides replacements:

    base      the stock centre crop (reference, already cached)
    pad       long edge to 224, pad to square with a neutral colour      (1 view)
    two       width to 224, two 224x224 crops anchored at both ends      (2 views)
    padcrop   pad + centre crop: whole scene and detailed centre         (2 views)

Views are cached per split as (N, V, 512) float16 tensors so training and
evaluation only differ by which cache file they read.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import bootstrap  # noqa: F401  (path setup)

import torch
from PIL import Image
from torchvision import transforms

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
FILL = tuple(int(round(c * 255)) for c in MEAN)
SIZE = 224
BICUBIC = Image.Resampling.BICUBIC

_TO_TENSOR = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def _square_pad(im, size=SIZE):
    w, h = im.size
    scale = size / max(w, h)
    resized = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), BICUBIC)
    canvas = Image.new("RGB", (size, size), FILL)
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return canvas


def _centre_crop(im, size=SIZE):
    w, h = im.size
    scale = size / min(w, h)
    resized = im.resize((max(size, round(w * scale)), max(size, round(h * scale))), BICUBIC)
    left = (resized.width - size) // 2
    top = (resized.height - size) // 2
    return resized.crop((left, top, left + size, top + size))


def views_base(im):
    return [_centre_crop(im)]


def views_pad(im):
    return [_square_pad(im)]


def views_two(im):
    """Two squares anchored at opposite ends; together they cover 1 <= r <= 2."""
    w, h = im.size
    if h >= w:  # portrait
        resized = im.resize((SIZE, max(SIZE, round(h * SIZE / w))), BICUBIC)
        first = resized.crop((0, 0, SIZE, SIZE))
        second = resized.crop((0, resized.height - SIZE, SIZE, resized.height))
    else:  # landscape
        resized = im.resize((max(SIZE, round(w * SIZE / h)), SIZE), BICUBIC)
        first = resized.crop((0, 0, SIZE, SIZE))
        second = resized.crop((resized.width - SIZE, 0, resized.width, SIZE))
    return [first, second]


def views_padcrop(im):
    return [_square_pad(im), _centre_crop(im)]


VIEW_FNS = {"base": views_base, "pad": views_pad, "two": views_two, "padcrop": views_padcrop}
VIEW_COUNT = {name: len(fn(Image.new("RGB", (300, 200)))) for name, fn in VIEW_FNS.items()}


def _load_views(path, fn):
    with Image.open(path) as im:
        im = im.convert("RGB")
        return [_TO_TENSOR(view) for view in fn(im)]


@torch.no_grad()
def encode_split(model, proc, part, variant, device="cuda", batch=128, workers=8):
    """Encode every image of a frame into (N, V, 512) L2-normalised features.

    Decoding and resizing happen on a thread pool: PIL releases the GIL, and doing
    this serially leaves the GPU idle (measured at 2% utilisation).
    """
    fn = VIEW_FNS[variant]
    n_views = VIEW_COUNT[variant]
    paths = list(part["img_path"])
    feats = [[] for _ in range(n_views)]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(paths), batch):
            chunk = paths[i : i + batch]
            views = list(pool.map(lambda p: _load_views(p, fn), chunk))
            for v in range(n_views):
                pixel = torch.stack([view[v] for view in views]).to(device)
                out = model.get_image_features(pixel_values=pixel, interpolate_pos_encoding=True)
                if not isinstance(out, torch.Tensor):
                    out = out.pooler_output
                feats[v].append(torch.nn.functional.normalize(out, dim=-1).half().cpu())
            if i % (batch * 8) == 0:
                print(f"  {i}/{len(paths)}", flush=True)
    return torch.stack([torch.cat(f) for f in feats], dim=1)  # (N, V, 512)


def cache_path(split, variant):
    return os.path.join(bootstrap.RESULTS, "cache", f"{split}_{variant}.pt")


def build_cache(model, proc, df, split, variant, device="cuda"):
    part = df[df["split"] == split].reset_index(drop=True) if split != "all" else df.reset_index(drop=True)
    path = cache_path(split, variant)
    if os.path.exists(path):
        blob = torch.load(path, weights_only=False)
        if blob["feats"].shape[0] == len(part):
            print(f"[skip] {split}/{variant} {tuple(blob['feats'].shape)}")
            return blob
    print(f"[encode] {split}/{variant}: {len(part)} images x {VIEW_COUNT[variant]} views")
    feats = encode_split(model, proc, part, variant, device=device)
    blob = {"feats": feats, "ids": torch.tensor(part["img_id"].values, dtype=torch.long)}
    torch.save(blob, path)
    return blob


def load_cached(split, variant):
    blob = torch.load(cache_path(split, variant), weights_only=False)
    return blob["feats"], blob["ids"]
