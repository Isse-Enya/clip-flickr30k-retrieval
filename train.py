"""Fine-tune the text side of CLIP for image-text retrieval.

The visual tower stays frozen and its features come from the cache, so only
text-side parameters are trained. What is trained is the main experimental knob:

    --unfreeze-layers 0    only text_projection (parameter-efficient baseline)
    --unfreeze-layers 2    last two transformer layers + final layer norm
    --unfreeze-layers 4    last four
    --unfreeze-layers 12   the whole text transformer (upper bound)
    --lora-rank 8          LoRA adapters on every text linear layer

Training is specified in optimisation steps rather than epochs so that runs with
different batch sizes receive the same number of updates; `--epochs` is kept as a
convenience that converts to steps.

    python train.py --tag proj_only_s0 --unfreeze-layers 0 --steps 3600 --seed 0
"""

import argparse
import json
import math
import os
import time

import bootstrap  # noqa: F401  (path setup)

import torch
import torch.nn as nn
import torch.nn.functional as F

import clip_utils
import evaluate as E
import flickr_data

CAPTIONS_PER_IMAGE = 5


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with the base layer frozen."""

    def __init__(self, base, rank=8, alpha=16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / rank
        # match the base layer's device/dtype: the model is already on the GPU here
        ref = base.weight
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=ref.device, dtype=ref.dtype))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=ref.device, dtype=ref.dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.scale * ((x @ self.A.T) @ self.B.T)


def apply_lora(module, rank, alpha):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank, alpha))
        else:
            apply_lora(child, rank, alpha)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="run")
    p.add_argument("--steps", type=int, default=0, help="optimisation steps; overrides --epochs")
    p.add_argument("--epochs", type=int, default=8, help="used only when --steps is 0")
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--unfreeze-layers", type=int, default=0, choices=[0, 1, 2, 4, 6, 12])
    p.add_argument("--lora-rank", type=int, default=0, help="0 disables LoRA")
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--learnable-scale", action="store_true", help="train logit_scale like the original CLIP")
    p.add_argument("--extra-neg", type=int, default=0,
                   help="extra negatives sampled from the frozen image gallery each step (0 = in-batch only)")
    p.add_argument("--variant", default="base",
                   help="image preprocessing: base (centre crop), pad, two, padcrop -- needs its own cache")
    p.add_argument("--loss", choices=["softmax", "siglip"], default="softmax")
    p.add_argument("--siglip-bias", type=float, default=-20.0,
                   help="initial bias for the sigmoid loss; must offset scale*mean_negative_similarity")
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True,
                   help="trade compute for memory (default on: LoRA and the full text tower both "
                        "retain every layer's activations and would exhaust a 12 GB card)")
    p.add_argument("--warmup-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-batches", type=int, default=0, help="smoke test: stop after N steps")
    return p.parse_args()


def set_trainable(model, unfreeze_layers, use_lora):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.text_projection.parameters():
        p.requires_grad = True
    if use_lora:
        for m in model.text_model.modules():
            if isinstance(m, LoRALinear):
                m.A.requires_grad = True
                m.B.requires_grad = True
    layers = model.text_model.encoder.layers
    for layer in layers[max(0, len(layers) - unfreeze_layers) :]:
        for p in layer.parameters():
            p.requires_grad = True
    if unfreeze_layers:
        for p in model.text_model.final_layer_norm.parameters():
            p.requires_grad = True
    return [p for p in model.parameters() if p.requires_grad]


def sample_batch(img_feats, captions, batch_size, generator):
    n = len(captions)
    idx = torch.randint(0, n, (batch_size,), generator=generator)
    texts = [
        captions[i][int(torch.randint(0, CAPTIONS_PER_IMAGE, (1,), generator=generator))]
        for i in idx.tolist()
    ]
    return idx.to(img_feats.device), texts


def _join(img_batch, img_extra):
    return img_batch if img_extra is None else torch.cat([img_batch, img_extra], dim=0)


def _pair_sims(text_feats, all_img):
    """(B, D) x (N, V, D) -> (B, N), taking the best view per pair."""
    sims = torch.einsum("bd,nvd->bnv", text_feats, all_img)
    return sims.max(dim=-1).values if sims.dim() == 3 else sims


def _mask(logits, collide):
    """Extra negatives that happen to be the batch's own image must not count."""
    if collide is None:
        return logits
    return logits.masked_fill(collide, -1e4)


def softmax_neg_loss(img_batch, img_extra, collide, text_feats, scale):
    """InfoNCE with additional negatives drawn from the frozen gallery.

    The text->image direction sees batch + extra negatives; image->text keeps the
    in-batch block only, so the two directions stay comparable to earlier runs.
    """
    all_img = _join(img_batch, img_extra)
    logits = _mask(scale * _pair_sims(text_feats, all_img), collide)
    n = text_feats.shape[0]
    labels = torch.arange(n, device=logits.device)
    l_t2i = F.cross_entropy(logits, labels)
    l_i2t = F.cross_entropy(logits[:, :n].T, labels)
    return 0.5 * (l_t2i + l_i2t)


def siglip_neg_loss(img_batch, img_extra, collide, text_feats, scale, bias):
    """Pairwise sigmoid loss (SigLIP); targets are +1 for matches, -1 otherwise."""
    all_img = _join(img_batch, img_extra)
    logits = scale * _pair_sims(text_feats, all_img) + bias
    n = text_feats.shape[0]
    targets = torch.full_like(logits, -1.0)
    targets[torch.arange(n, device=logits.device), torch.arange(n, device=logits.device)] = 1.0
    valid = torch.ones_like(logits, dtype=torch.bool) if collide is None else ~collide
    loss = -F.logsigmoid(targets * logits)
    l_t2i = (loss * valid).sum() / valid.sum()
    # image->text direction over the in-batch block
    block = logits[:, :n]
    t_block = torch.full_like(block, -1.0)
    t_block[torch.arange(n, device=block.device), torch.arange(n, device=block.device)] = 1.0
    loss_i = -F.logsigmoid(t_block * block.T)
    return 0.5 * (l_t2i + loss_i.mean())


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    df = flickr_data.load_annotations()
    train = df[df["split"] == "train"].reset_index(drop=True)
    if args.variant == "base":
        cached, img_ids = E.load_cache("train")
        img_feats = cached.float().unsqueeze(1)  # (N, 1, D): single centre-crop view
    else:
        import variants

        cached, img_ids = variants.load_cached("train", args.variant)
        img_feats = cached.float()  # (N, V, D)
    order = train.set_index("img_id").loc[img_ids.tolist()].reset_index()
    captions = order["captions"].apply(list).tolist()
    img_feats = img_feats.to("cuda")
    n_views = img_feats.shape[1]

    model, proc = clip_utils.load_clip(bootstrap.CLIP_DIR)
    if args.grad_checkpoint:
        model.text_model.gradient_checkpointing_enable()
    if args.lora_rank:
        apply_lora(model.text_model, args.lora_rank, args.lora_alpha)
    trainable = set_trainable(model, args.unfreeze_layers, bool(args.lora_rank))
    if args.learnable_scale:
        model.logit_scale.requires_grad = True
        trainable.append(model.logit_scale)
    siglip_bias = None
    if args.loss == "siglip":
        siglip_bias = torch.tensor(args.siglip_bias, device="cuda", requires_grad=True)
        trainable.append(siglip_bias)

    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    steps_per_epoch = max(1, len(train) // args.batch_size)
    total_steps = args.steps or steps_per_epoch * args.epochs
    if args.limit_batches:
        total_steps = min(total_steps, args.limit_batches)
    warmup = int(total_steps * args.warmup_frac)
    print(
        f"trainable {n_train / 1e6:.2f}M / {n_total / 1e6:.1f}M params  "
        f"unfreeze={args.unfreeze_layers} lora={args.lora_rank} steps={total_steps} bs={args.batch_size} "
        f"variant={args.variant}({n_views} view{'s' if n_views > 1 else ''})",
        flush=True,
    )

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / max(warmup, 1)
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return args.lr * 0.5 * (1 + math.cos(math.pi * progress))

    logit_scale = model.logit_scale.exp().detach()

    history, best = [], {"score": -1.0, "step": -1, "metrics": None}
    t_start = time.time()
    running, seen = 0.0, 0
    model.vision_model.eval()

    for step in range(total_steps):
        model.text_model.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        idx, texts = sample_batch(img_feats, captions, args.batch_size, gen)
        enc = proc(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77)
        enc = {k: v.to("cuda") for k, v in enc.items()}
        text_feats = F.normalize(clip_utils._as_tensor(model.get_text_features(**enc)), dim=-1)
        scale = model.logit_scale.exp() if args.learnable_scale else logit_scale
        img_batch = img_feats[idx]
        collide = None
        img_extra = None
        if args.extra_neg:
            extra_idx = torch.randint(0, img_feats.shape[0], (args.extra_neg,), generator=gen).to(idx.device)
            img_extra = img_feats[extra_idx]
            # full (B, B+K) mask: False for the in-batch block, per-row for the extras
            collide = torch.zeros(
                (idx.shape[0], idx.shape[0] + args.extra_neg), dtype=torch.bool, device=idx.device
            )
            collide[:, idx.shape[0] :] = extra_idx.unsqueeze(0) == idx.unsqueeze(1)
        if args.loss == "siglip":
            loss = siglip_neg_loss(img_batch, img_extra, collide, text_feats, scale, siglip_bias)
        else:
            loss = softmax_neg_loss(img_batch, img_extra, collide, text_feats, scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        running += loss.item() * len(idx)
        seen += len(idx)

        if (step + 1) % args.eval_every == 0 or step == total_steps - 1:
            if args.variant == "base":
                metrics = E.evaluate_split(model, proc, "val")
            else:
                import variant_eval

                metrics = variant_eval.evaluate_split(model, proc, "val", args.variant)
            score = (metrics["t2i_R@1"] + metrics["i2t_R@1"]) / 2
            elapsed = time.time() - t_start
            print(
                f"step {step + 1:5d}/{total_steps}  loss {running / max(seen, 1):.4f}  "
                f"val t2i@ {metrics['t2i_R@1']:.3f}/{metrics['t2i_R@5']:.3f} "
                f"i2t@ {metrics['i2t_R@1']:.3f}/{metrics['i2t_R@5']:.3f}  "
                f"({elapsed / 60:.1f} min)",
                flush=True,
            )
            history.append({"step": step + 1, "loss": running / max(seen, 1), "time_s": elapsed, "val": metrics})
            running, seen = 0.0, 0
            if score > best["score"]:
                best = {"score": score, "step": step + 1, "metrics": metrics}
                best_state = {
                    k: v.detach().half().cpu()
                    for k, v in model.state_dict().items()
                    if k in {n for n, p in model.named_parameters() if p.requires_grad}
                }

    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    state = best_state if best["metrics"] else {
        k: v.detach().half().cpu() for k, v in model.state_dict().items() if k in trainable_names
    }
    torch.save(state, os.path.join(bootstrap.CHECKPOINTS, f"{args.tag}.pt"))

    model.load_state_dict({k: v.float().to("cuda") for k, v in state.items()}, strict=False)
    model.eval()
    if args.variant == "base":
        test_metrics = E.evaluate_split(model, proc, "test")
    else:
        import variant_eval

        test_metrics = variant_eval.evaluate_split(model, proc, "test", args.variant)

    record = {
        "tag": args.tag,
        "config": vars(args),
        "steps": total_steps,
        "epochs_equivalent": total_steps / steps_per_epoch,
        "params_total": n_total,
        "params_trainable": n_train,
        "train_time_s": time.time() - t_start,
        "history": history,
        "best": best,
        "test": test_metrics,
    }
    out = os.path.join(bootstrap.RECORDS, f"{args.tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(
        f"test t2i {test_metrics['t2i_R@1']:.3f}/{test_metrics['t2i_R@5']:.3f}/{test_metrics['t2i_R@10']:.3f} "
        f"(MedR {test_metrics['t2i_MedR']:.0f})  "
        f"i2t {test_metrics['i2t_R@1']:.3f}/{test_metrics['i2t_R@5']:.3f}/{test_metrics['i2t_R@10']:.3f} "
        f"(MedR {test_metrics['i2t_MedR']:.0f})  -> {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
