"""Does input resolution (or aspect handling) help? Measured on zero-shot CLIP.

Two things get conflated when people "raise the resolution":

  * the encoder's native size: ViT-B/32 was trained at 224, so 320 is off-distribution
    and positional embeddings must be interpolated;
  * what the resize does to the picture: the default squashes the short edge to 224
    and centre-crops, throwing away the sides of wide images.

This probe isolates both on the 1,000-image test split, using the untouched
zero-shot model so the numbers compare like with like. Our fine-tuned text tower
is tied to 224 features, so it is not the right instrument here.

    python resize_probe.py
"""

import bootstrap  # noqa: F401  (path setup)

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

import clip_utils
import evaluate as E
import retrieval_eval as R

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
FILL = tuple(int(round(c * 255)) for c in CLIP_MEAN)  # neutral padding colour

SETTINGS = [(224, "crop"), (320, "crop"), (224, "pad"), (320, "pad"), (224, "squash")]


def build(size, mode):
    tail = [transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)]
    if mode == "crop":
        head = [transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),
                transforms.CenterCrop(size)]
    elif mode == "squash":
        head = [transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC)]
    elif mode == "pad":
        head = []  # handled manually below (needs the box, not a tensor)
    else:
        raise ValueError(mode)
    return transforms.Compose(head + tail)


def pad_to_square(im, size):
    w, h = im.size
    scale = size / max(w, h)
    im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), FILL)
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


@torch.no_grad()
def encode(model, paths, size, mode, device="cuda", batch=64):
    tf = build(size, mode) if mode != "pad" else transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)]
    )
    feats = []
    for i in range(0, len(paths), batch):
        tensors = []
        for p in paths[i : i + batch]:
            with Image.open(p) as im:
                im = im.convert("RGB")
                if mode == "pad":
                    im = pad_to_square(im, size)
                tensors.append(tf(im))
        pixel = torch.stack(tensors).to(device)
        out = clip_utils._as_tensor(
            model.get_image_features(pixel_values=pixel, interpolate_pos_encoding=True)
        )
        feats.append(F.normalize(out, dim=-1))
    return torch.cat(feats)


def main():
    model, proc = clip_utils.load_clip(bootstrap.CLIP_DIR)
    img_feats, texts, cap2img, img2caps = E.build_corpus("test")
    paths = E.flickr_data.load_annotations()
    test = paths[paths["split"] == "test"].reset_index(drop=True)
    order = test.set_index("img_id").loc[torch.load(
        f"{bootstrap.RESULTS}/cache/test_image_ids.pt").tolist()].reset_index()
    image_paths = list(order["img_path"])

    txt = clip_utils.encode_text(model, proc, texts, device="cuda")

    print(f"{'setting':16} {'t2i R@1':>8} {'t2i R@5':>8} {'i2t R@1':>8} {'i2t R@5':>8}")
    baseline = None
    for size, mode in SETTINGS:
        feats = encode(model, image_paths, size, mode)
        t2i = R.text_to_image(feats, txt, cap2img.to("cuda"))
        i2t = R.image_to_text(feats, txt, img2caps.to("cuda"))
        if baseline is None:
            baseline = (t2i["R@1"], i2t["R@1"])
        delta = f"  (Δ t2i {t2i['R@1'] - baseline[0]:+.3f}, Δ i2t {i2t['R@1'] - baseline[1]:+.3f})"
        print(f"{size}px {mode:10} {t2i['R@1']:8.3f} {t2i['R@5']:8.3f} {i2t['R@1']:8.3f} {i2t['R@5']:8.3f}{delta}")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
