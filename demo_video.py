"""Build a short demo video: slides + an animated top-5 retrieval walkthrough.

Renders every frame with matplotlib, then encodes with ffmpeg (D:\\ffmpeg).

    python demo_video.py --tag u12_s0

Output: results/demo.mp4 (~2.5 minutes)
"""

import argparse
import os
import shutil
import subprocess

import bootstrap  # noqa: F401  (path setup)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torch

import clip_utils
import evaluate as E
import flickr_data

FFMPEG = shutil.which("ffmpeg") or r"D:\ffmpeg\bin\ffmpeg.exe"
W, H, DPI = 12.8, 7.2, 100  # 1280x720
FPS = 12


def slide(fig, path):
    fig.set_size_inches(W, H)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)


def text_slide(title, lines, path, subtitle=None):
    fig = plt.figure()
    fig.patch.set_facecolor("white")
    fig.text(0.5, 0.80, title, ha="center", fontsize=26, weight="bold")
    if subtitle:
        fig.text(0.5, 0.72, subtitle, ha="center", fontsize=13, color="#555555")
    fig.text(0.10, 0.62, "\n".join(lines), va="top", fontsize=14, linespacing=2.0, family="monospace")
    slide(fig, path)


def image_slide(img_path, path, title=None):
    fig = plt.figure()
    if title:
        fig.text(0.5, 0.94, title, ha="center", fontsize=18, weight="bold")
    ax = fig.add_axes([0.03, 0.02, 0.94, 0.88])
    with Image.open(img_path) as im:
        ax.imshow(im.convert("RGB"))
    ax.axis("off")
    slide(fig, path)


def retrieval_frames(model, proc, df, n_queries, outdir):
    """One text frame per query plus one frame per revealed neighbour."""
    part = df[df["split"] == "test"].reset_index(drop=True)
    img_feats, texts, cap2img, _ = E.build_corpus("test", df)
    img_feats = img_feats.to("cuda")
    txt_feats = clip_utils.encode_text(model, proc, texts, device="cuda")
    sims = txt_feats @ img_feats.T

    step = max(1, len(part) // n_queries)
    picks = list(range(0, min(len(part) * 5, n_queries * step), step))[:n_queries]
    frames = []
    for qi, cap_idx in enumerate(picks):
        caption = texts[cap_idx]
        target = int(cap2img[cap_idx])
        topk = sims[cap_idx].topk(5).indices.tolist()
        for reveal in range(0, 6):
            fig = plt.figure()
            fig.text(0.5, 0.92, f"query {qi + 1}/{len(picks)}", ha="center", fontsize=13, color="#777777")
            fig.text(0.5, 0.83, f"\u201c{caption}\u201d", ha="center", fontsize=17, weight="bold")
            for col in range(5):
                ax = fig.add_axes([0.03 + col * 0.192, 0.18, 0.175, 0.58])
                if col < reveal:
                    idx = topk[col]
                    with Image.open(part.iloc[idx]["img_path"]) as im:
                        ax.imshow(im.convert("RGB"))
                    hit = idx == target
                    ax.set_title(
                        f"#{col + 1}  {sims[cap_idx, idx]:.2f}" + ("  \u2713" if hit else ""),
                        fontsize=10,
                        color="#117711" if hit else "#222222",
                    )
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_color((0, 0.6, 0) if hit else (0.7, 0.7, 0.7))
                        spine.set_linewidth(3 if hit else 1)
                else:
                    # placeholder so the empty slots still show the layout
                    ax.set_facecolor("#ececec")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.set_title(f"#{col + 1}", fontsize=10, color="#aaaaaa")
                    for spine in ax.spines.values():
                        spine.set_color("#dcdcdc")
            path = os.path.join(outdir, f"q{qi:02d}_r{reveal}.png")
            slide(fig, path)
            frames.append((path, 2.0 if reveal == 0 else 1.1))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="u12_s0")
    ap.add_argument("--queries", type=int, default=10)
    args = ap.parse_args()

    # A fixed directory inside results/: freshly created temp dirs are not writable
    # under the file sandbox.
    outdir = os.path.join(bootstrap.RESULTS, "frames")
    if os.path.isdir(outdir):
        shutil.rmtree(outdir, ignore_errors=True)
    os.makedirs(outdir, exist_ok=True)
    slides = []

    p = os.path.join(outdir, "s0.png")
    text_slide(
        "CLIP text-side fine-tuning for image-text retrieval",
        [
            "Flickr30k, official split (29,000 / 1,014 / 1,000)",
            "visual tower frozen  ->  image features cached once",
            "trained: text projection, last K layers, or LoRA",
            "metrics: Recall@1/5/10 and MedR, both directions",
        ],
        p,
        subtitle="course project  \u00b7  topic 14",
    )
    slides.append((p, 8.0))

    for name, title, dur in (
        ("fig_curves.png", "Validation Recall@1 during training", 10.0),
        ("fig_bars.png", "Test Recall@1 by configuration (mean \u00b1 std)", 10.0),
        ("fig_ablation.png", "Batch size and learning-rate ablations", 10.0),
    ):
        src = os.path.join(bootstrap.FIGURES, name)
        if os.path.exists(src):
            p = os.path.join(outdir, f"v_{name}")
            image_slide(src, p, title)
            slides.append((p, dur))

    df = flickr_data.load_annotations()
    model, proc = clip_utils.load_clip(bootstrap.CLIP_DIR)
    ckpt = os.path.join(bootstrap.CHECKPOINTS, f"{args.tag}.pt")
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float().to("cuda") for k, v in state.items()}, strict=False)
    model.eval()

    print(f"rendering retrieval frames for {args.queries} queries ...", flush=True)
    slides += retrieval_frames(model, proc, df, args.queries, outdir)

    for name, title, dur in (
        ("fig_error_buckets.png", "Where the gains come from", 10.0),
        ("fig_embedding_tsne.png", "Embedding alignment before / after", 10.0),
    ):
        src = os.path.join(bootstrap.FIGURES, name)
        if os.path.exists(src):
            p = os.path.join(outdir, f"z_{name}")
            image_slide(src, p, title)
            slides.append((p, dur))

    p = os.path.join(outdir, "end.png")
    text_slide(
        "Take-aways",
        [
            "text-side adaptation lifts t2i R@1 from 0.587 to 0.727",
            "LoRA (1.15M) + 2048 cached negatives matches the full tower",
            "negatives, not batch size: bs32 + 2048 == bs128 in-batch",
            "longer training overfits; 3600 steps is already the plateau",
        ],
        p,
    )
    slides.append((p, 8.0))

    listing = os.path.join(outdir, "list.txt")
    with open(listing, "w", encoding="utf-8") as f:
        for path, dur in slides:
            f.write(f"file '{path.replace(chr(92), '/')}'\n")
            f.write(f"duration {dur}\n")
        f.write(f"file '{slides[-1][0].replace(chr(92), '/')}'\n")

    out = os.path.join(bootstrap.RESULTS, "demo.mp4")
    cmd = [
        FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", listing,
        "-vf", f"fps={FPS},format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "20", out,
    ]
    print("encoding ...", flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    total = sum(d for _, d in slides)
    print(f"wrote {out}  ({len(slides)} frames, ~{total / 60:.1f} min)")


if __name__ == "__main__":
    main()
