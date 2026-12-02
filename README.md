# Flickr30k 图文检索：CLIP 文本侧微调（课程大作业 · 选题 14）

冻结 CLIP ViT-B/32 的视觉塔并缓存图像特征，只训练文本侧参数，比较三种参数高效微调策略在
双向图文检索上的效果。

## 1. 任务与数据

| 项目 | 说明 |
|---|---|
| 数据集 | Flickr30k（`nlphuji/flickr30k` 镜像，原图 + 5 条 caption/图） |
| 官方划分 | train 29,000 / val 1,014 / test 1,000（按图划分，同一图的 5 条 caption 必在同一划分） |
| 预训练模型 | `openai/clip-vit-base-patch32`（151.3M 参数：视觉 87.5M + 文本 63.2M） |
| 指标 | Recall@1/5/10、MedR，双向（t2i / i2t） |

数据泄漏控制：划分来自官方 `split` 字段；图像特征按 `img_id` 对齐，验证/测试集的 caption 从不参与训练。

## 2. 环境（重要）

本机沙箱内 **pip 不可用**（解包阶段被拒），且 PowerShell/curl 的 HTTPS 因 Schannel 缺凭据不可用，
但 Python 的 OpenSSL 可用。因此依赖走自带的安装器：

```powershell
# 依赖安装（走清华源，解包到 .pylibs/）
python install_deps.py

# 资产下载（HF 镜像，支持断点续传）
$env:HF_ENDPOINT="https://hf-mirror.com"
python download_assets.py
```

- Python 解释器：`D:\Miniconda\envs\nndl\python.exe`（torch 2.14.0+cu132, CUDA 可用）
- 额外依赖放在 `.pylibs/`，由 `bootstrap.py` 追加到 `sys.path` 末尾，绝不覆盖 conda 里的 CUDA 版 torch
- 已解析版本见 `requirements.lock.txt`

## 3. 复现步骤

```powershell
python prepare_data.py          # 解压 31,783 张图 + 校验标注与可用性
python preflight.py             # 显存/吞吐预检（文档要求的三步预检）
python complexity.py            # Params / FLOPs / 延迟（单样本与批处理）
python cache_image_features.py  # 冻结视觉塔，一次性缓存图像特征（~6 分钟）
python evaluate.py              # 零样本基线

# 完整实验网格（23 个 run，固定 3600 步，每 300 步验证；约 90 分钟，可断点续跑）
python run_suite.py --suite all

python make_figures.py          # 汇总表（mean±std、MedR）+ 曲线/柱状图
python analyze_errors.py --tag u4_s0   # 分桶失败分析
python embedding_viz.py --tag u4_s0    # 微调前后 embedding t-SNE 与正负间距
python showcase.py --tag u12_s0        # 检索可视化
python demo_video.py --tag u12_s0      # 演示视频 results/demo.mp4（约 2.5 分钟）
python build_notebook.py               # 生成并执行交付 notebook
```

单项运行示例：

```powershell
python train.py --tag u4_s0 --unfreeze-layers 4 --lr 2e-5 --seed 0 --steps 3600
python train.py --tag lora8_s0 --lora-rank 8 --lr 1e-4 --seed 0 --steps 3600
python train.py --tag u12_s0 --unfreeze-layers 12 --lr 1e-5 --seed 0 --steps 3600
```

## 4. 方法

视觉塔完全冻结，图像特征离线缓存为 `results/cache/<split>_image_feats.pt`（fp16, L2 归一化）。
每个训练步采样 B=128 张图、每图随机 1 条 caption，用 CLIP 的对称 InfoNCE（批内负样本）：

```
logits = (1/τ) · T̂ Îᵀ ,  L = ½[CE(logits, y) + CE(logitsᵀ, y)],  y = arange(B)
```

τ 取训练时 CLIP 的 `logit_scale`（初始 100）并保持固定；文本侧可训练部分由 `--unfreeze-layers` 控制：

| tag | 可训练参数 |
|---|---|
| `proj_only` | 仅 `text_projection`（0.26M） |
| `last2` | 最后 2 层 Transformer + final layer norm + projection |
| `last4` | 最后 4 层 + final layer norm + projection |

## 5. 结果

见 `results/summary.md`（由 `make_figures.py` 生成）。模型选择只用验证集，测试集只在最后评一次。

## 7. 本地检索服务

零依赖（只用标准库），启动后在浏览器打开即可用：

```powershell
python serve.py                       # http://127.0.0.1:8008，检索 test 划分的 1,000 张图
python serve.py --split all           # 全库 31,783 张（首次编码约 40 秒，之后走缓存）
python serve.py --images D:\photos    # 检索自己的图片文件夹
python serve.py --port 8080 --host 0.0.0.0   # 局域网可访问（仅演示用）
```

用自己的图片：`--images` 指定文件夹即可，会递归扫描 jpg/png/webp/bmp/gif。
显示文案优先读同目录下的 `captions.csv`（列为 `file,caption`，`file` 用相对路径或文件名），
没有的话用文件名（下划线/连字符转空格）当标签。图片增删会自动使缓存失效。

接口：`GET /`（页面）、`GET /api/search?q=...&k=8`（文搜图）、
`POST /api/search_by_image?k=5`（图搜文，请求体直接放图片字节）、`GET /img/<n>`、`GET /api/status`。
图像特征在首次启动时编码并缓存到 `results/serve_<source>.pt`；描述向量在启动时一次性编码（test 划分 5000 条约 18 秒）。

## 8. 文件说明

| 文件 | 作用 |
|---|---|
| `bootstrap.py` | 路径与 `sys.path` 设置（每个脚本首先 import） |
| `install_deps.py` | 无 pip 的 wheel 安装器 |
| `download_assets.py` | 资产下载（断点续传） |
| `probe_assets.py` / `speedtest.py` | 下载前探测体积与带宽 |
| `prepare_data.py` | 解压、标注校验、划分统计 |
| `preflight.py` | 显存/吞吐/单样本推理预检 |
| `clip_utils.py` | CLIP 特征接口（兼容 transformers 5.x 返回值差异） |
| `flickr_data.py` | 标注解析与划分 |
| `cache_image_features.py` | 冻结视觉塔特征缓存 |
| `retrieval_eval.py` | Recall@k / MedR 实现 |
| `evaluate.py` | 统一评测入口（零样本与训练后共用） |
| `train.py` | 文本侧微调训练脚本 |
| `make_figures.py` | 汇总表与图表（按 seed 聚合 mean±std） |
| `analyze_errors.py` | 按 caption 类型分桶的失败分析 |
| `embedding_viz.py` | t-SNE 与匹配/随机相似度分布 |
| `showcase.py` | 检索结果可视化 |
| `demo_video.py` | 生成演示视频 |
| `run_suite.py` | 实验网格驱动（可断点续跑） |
| `build_notebook.py` | 生成并执行 `.ipynb` 交付件 |
| `serve.py` | 本地检索服务（标准库 HTTP，零第三方依赖） |
