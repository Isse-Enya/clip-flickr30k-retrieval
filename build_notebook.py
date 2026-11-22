"""Build and execute the deliverable notebook.

Produces `clip_retrieval_demo.ipynb` in the project root with real execution
outputs: environment, dataset statistics, the results table assembled from every
run record, the figures, a live retrieval demo on the test split, and the
complexity numbers.

    python build_notebook.py

Training itself is not re-run inside the notebook (each run takes minutes); the
notebook reads the recorded metrics and reproduces the qualitative behaviour of
the trained model, which keeps it executable in under a minute.
"""

import json
import os
import subprocess
import sys

import bootstrap  # noqa: F401  (must come first: puts .pylibs on sys.path)

import nbformat as nbf

NOTEBOOK = os.path.join(bootstrap.ROOT, "clip_retrieval_demo.ipynb")
KERNEL_DIR = os.path.join(bootstrap.ROOT, ".kernels")
KERNEL_NAME = "python-nndl"


def register_kernel():
    """A kernelspec that points at this project's interpreter.

    Jupyter looks for <data_dir>/kernels/<name>/kernel.json, so the spec is nested
    one level deeper than the data dir we export.
    """
    path = os.path.join(KERNEL_DIR, "kernels", KERNEL_NAME)
    os.makedirs(path, exist_ok=True)
    spec = {
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "nndl (clip_retrieval)",
        "language": "python",
        # ipykernel itself lives in .pylibs, so the kernel needs it on the path
        "env": {"PYTHONPATH": bootstrap.DEPS},
    }
    with open(os.path.join(path, "kernel.json"), "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)


def build():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# CLIP 文本侧微调：Flickr30k 图文检索\n\n"
        "课程大作业选题 14 的可执行交付件。视觉塔全程冻结，图像特征离线缓存，只训练文本侧参数。\n\n"
        "本 notebook 读取 `results/records/*.json` 中的真实训练记录，重建结果表与图表，并在测试集上做一次真实的检索演示。"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 1. 环境"))
    cells.append(nbf.v4.new_code_cell(
        "import bootstrap  # noqa: F401  path setup: adds .pylibs, creates result dirs\n"
        "bootstrap.describe()\n"
        "import torch, transformers\n"
        "print('transformers', transformers.__version__)"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 2. 数据：官方划分与 caption 统计"))
    cells.append(nbf.v4.new_code_cell(
        "import flickr_data\n"
        "df = flickr_data.load_annotations()\n"
        "flickr_data.stats(df)"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 3. 结果表\n\n每个 run 固定 3600 步，按 seed 聚合为 mean ± std。测试集只在每个 run 结束时评一次。"
    ))
    cells.append(nbf.v4.new_code_cell(
        "import glob, json, re\n"
        "import pandas as pd\n"
        "import make_figures  # single source of truth for which records count\n"
        "runs_raw = make_figures.load_runs()\n"
        "rows = []\n"
        "for tag, r in runs_raw.items():\n"
        "    t = r['test']\n"
        "    rows.append({'run': tag, 'setting': tag.rsplit('_s', 1)[0], 'seed': int(tag.rsplit('_s', 1)[1]),\n"
        "                 'trainable_M': round(r['params_trainable'] / 1e6, 2),\n"
        "                 't2i_R@1': t['t2i_R@1'], 't2i_R@5': t['t2i_R@5'], 't2i_MedR': t['t2i_MedR'],\n"
        "                 'i2t_R@1': t['i2t_R@1'], 'i2t_R@5': t['i2t_R@5'], 'i2t_MedR': t['i2t_MedR']})\n"
        "runs = pd.DataFrame(rows)\n"
        "agg = (runs.groupby('setting')\n"
        "       .agg(seeds=('seed', 'count'), trainable_M=('trainable_M', 'first'),\n"
        "            t2i_R1=('t2i_R@1', 'mean'), t2i_R1_std=('t2i_R@1', 'std'),\n"
        "            i2t_R1=('i2t_R@1', 'mean'), i2t_R1_std=('i2t_R@1', 'std'),\n"
        "            t2i_R5=('t2i_R@5', 'mean'), i2t_R5=('i2t_R@5', 'mean'))\n"
        "       .round(3).sort_values('t2i_R1', ascending=False))\n"
        "print('runs on disk:', len(runs))\n"
        "agg"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 4. 零样本基线"))
    cells.append(nbf.v4.new_code_cell(
        "zs = json.load(open('results/records/zeroshot_baseline.json', encoding='utf-8'))['test']\n"
        "pd.Series(zs).round(3)"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 5. 图表"))
    cells.append(nbf.v4.new_code_cell(
        "from IPython.display import Image, display\n"
        "for name in ['fig_curves', 'fig_bars', 'fig_ablation', 'fig_loss', 'fig_error_buckets', 'fig_embedding_tsne']:\n"
        "    p = f'results/figures/{name}.png'\n"
        "    if __import__('os').path.exists(p):\n"
        "        print(name)\n"
        "        display(Image(p, width=760))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 6. 现场检索演示（测试集，未参与训练）\n\n"
        "加载解冻 4 层的 checkpoint，对三条随机 caption 做 Top-5 图检索，并做一次图查文。"
    ))
    cells.append(nbf.v4.new_code_cell(
        "import os, torch\n"
        "import clip_utils, evaluate as E\n"
        "model, proc = clip_utils.load_clip(bootstrap.CLIP_DIR)\n"
        "ckpt = 'results/checkpoints/u4_s0.pt'\n"
        "state = torch.load(ckpt, map_location='cpu', weights_only=True)\n"
        "model.load_state_dict({k: v.float().to('cuda') for k, v in state.items()}, strict=False)\n"
        "model.eval()\n"
        "img_feats, texts, cap2img, img2caps = E.build_corpus('test', df)\n"
        "img_feats = img_feats.to('cuda')\n"
        "txt = clip_utils.encode_text(model, proc, texts[:5], device='cuda')\n"
        "sims = (txt @ img_feats.T).cpu()\n"
        "for i in range(3):\n"
        "    print(f'query: {texts[i]}')\n"
        "    for rank, j in enumerate(sims[i].topk(5).indices.tolist(), 1):\n"
        "        mark = 'HIT ' if j == int(cap2img[i]) else '    '\n"
        "        print(f'  {rank}. {mark}{sims[i, j]:.3f}  img {j}')\n"
        "    print()"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 7. 模型复杂度"))
    cells.append(nbf.v4.new_code_cell(
        "cx = json.load(open('results/records/complexity.json', encoding='utf-8'))\n"
        "print('params', {k: round(v / 1e6, 2) for k, v in cx['params'].items()}, '(M)')\n"
        "print('FLOPs ', {k: round(v / 1e9, 2) for k, v in cx['flops'].items() if k != 'convention'}, '(G)')\n"
        "print('latency', {k: round(v, 2) for k, v in cx['latency_ms'].items()}, '(ms)')\n"
        "print('throughput', {k: round(v, 1) for k, v in cx['throughput'].items()})"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 8. 复现\n\n"
        "```powershell\n"
        "python install_deps.py      # 依赖装入 .pylibs（本机 pip 不可用）\n"
        "$env:HF_ENDPOINT='https://hf-mirror.com'\n"
        "python download_assets.py   # Flickr30k + CLIP 权重\n"
        "python prepare_data.py\n"
        "python cache_image_features.py\n"
        "python evaluate.py          # 零样本基线\n"
        "python run_suite.py --suite all   # 23 个 run，约 90 分钟\n"
        "python make_figures.py; python analyze_errors.py; python embedding_viz.py; python make_video.py\n"
        "```"
    ))

    nb["cells"] = cells
    return nb


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true", help="write the notebook without executing it")
    args = ap.parse_args()

    register_kernel()
    nb = build()
    nbf.write(nb, NOTEBOOK)
    print(f"built {NOTEBOOK}")
    if args.build_only:
        return

    os.environ["JUPYTER_PATH"] = KERNEL_DIR
    # The kernel's connection file is normally written under %APPDATA%, which the
    # sandbox denies; keep the whole runtime directory inside the workspace.
    runtime = os.path.join(bootstrap.ROOT, ".jupyter_runtime")
    os.makedirs(runtime, exist_ok=True)
    os.environ["JUPYTER_RUNTIME_DIR"] = runtime
    os.environ["IPYTHONDIR"] = os.path.join(bootstrap.ROOT, ".ipython")
    from nbclient import NotebookClient

    nb = nbf.read(NOTEBOOK, as_version=4)
    client = NotebookClient(
        nb,
        timeout=900,
        kernel_name=KERNEL_NAME,
        resources={"metadata": {"path": bootstrap.ROOT}},
        allow_errors=True,
    )
    client.execute()
    nbf.write(nb, NOTEBOOK)

    errors = [
        out for cell in nb.cells if cell.cell_type == "code"
        for out in cell.get("outputs", []) if out.get("output_type") == "error"
    ]
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    produced = sum(1 for c in code_cells if c.get("outputs"))
    print(f"executed: {produced}/{len(code_cells)} code cells produced output, {len(errors)} errors")
    for err in errors[:3]:
        print(" ", err.get("ename"), err.get("evalue"))


if __name__ == "__main__":
    main()
