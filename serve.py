"""Local search service for the fine-tuned CLIP retriever.

Zero third-party web dependencies: a stdlib ThreadingHTTPServer serves one HTML
page, a JSON search endpoint, and the images themselves. The gallery is encoded
once at startup and cached, so queries take a few milliseconds.

    python serve.py                      # http://127.0.0.1:8008, test split
    python serve.py --port 8080 --split all
    python serve.py --images D:\\photos   # search your own folder
    python serve.py --host 0.0.0.0       # expose to the LAN (demo only)

Custom folders: every jpg/png/webp/bmp under the folder is indexed (recursively).
If a `captions.csv` sits next to them with `file,caption` columns, those captions
are shown; otherwise the filename is used as the label.

Endpoints
    GET /                the search page
    GET /api/search?q=..&k=8   JSON: matches with scores and captions
    GET /img/<n>         the n-th image of the gallery
    GET /api/status      model configuration, gallery size and source
"""

import argparse
import hashlib
import io
import json
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import bootstrap  # noqa: F401  (path setup)

import pandas as pd
import torch
from PIL import Image

import clip_utils
import flickr_data

STATE = {}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
CONTENT_TYPES = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
    ".webp": "image/webp", ".bmp": "image/bmp", ".gif": "image/gif",
}


def _encode_and_cache(model, proc, part, source, tag, device):
    feats = clip_utils.encode_images(model, proc, list(part["img_path"]), device=device, batch_size=128)
    captions = part["captions"].apply(list).tolist()
    torch.save({"feats": feats.cpu(), "captions": captions, "tag": tag, "source": source},
               os.path.join(bootstrap.RESULTS, f"serve_{source}.pt"))
    print(f"[cache] wrote serve_{source}.pt")
    return part, feats, captions


def build_from_dataset(model, proc, split, tag, device="cuda"):
    """Encode a Flickr30k split (the visual tower is frozen, so this is stable)."""
    df = flickr_data.load_annotations()
    part = df.reset_index(drop=True) if split == "all" else df[df["split"] == split].reset_index(drop=True)
    source = f"flickr30k-{split}"

    cache = os.path.join(bootstrap.RESULTS, f"serve_{source}.pt")
    if os.path.exists(cache):
        blob = torch.load(cache, weights_only=False)
        if blob["feats"].shape[0] == len(part) and blob.get("tag") == tag:
            print(f"[cache] {source}: {tuple(blob['feats'].shape)}")
            return part, blob["feats"].to(device), blob["captions"]

    return _encode_and_cache(model, proc, part, source, tag, device)


def _read_caption_map(folder):
    """Optional captions.csv with columns file,caption (paths relative to folder)."""
    path = folder / "captions.csv"
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        print(f"[warn] captions.csv unreadable ({exc}); falling back to filenames")
        return {}
    cols = {c.lower(): c for c in df.columns}
    file_col = cols.get("file") or cols.get("filename") or cols.get("image")
    cap_col = cols.get("caption") or cols.get("text") or cols.get("description")
    if not file_col or not cap_col:
        print("[warn] captions.csv needs a file and a caption column; ignoring")
        return {}
    return {str(r[file_col]).strip(): str(r[cap_col]).strip() for _, r in df.iterrows()}


def build_from_folder(model, proc, folder, tag, device="cuda"):
    """Index every image under a folder, with captions from CSV or filenames."""
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise SystemExit(f"not a folder: {folder}")

    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file())
    if not paths:
        raise SystemExit(f"no images found under {folder}")

    caption_map = _read_caption_map(folder)
    rows = []
    for p in paths:
        rel = p.relative_to(folder).as_posix()
        label = caption_map.get(rel) or caption_map.get(p.name) or p.stem.replace("_", " ").replace("-", " ")
        rows.append({"img_path": str(p), "captions": [label], "label": p.name})
    part = pd.DataFrame(rows)

    fingerprint = hashlib.sha1()
    for p in paths:
        st = p.stat()
        fingerprint.update(f"{p}|{st.st_size}|{int(st.st_mtime)}".encode())
    source = f"custom-{fingerprint.hexdigest()[:10]}"
    print(f"[gallery] {len(part)} images from {folder}")

    cache = os.path.join(bootstrap.RESULTS, f"serve_{source}.pt")
    if os.path.exists(cache):
        blob = torch.load(cache, weights_only=False)
        if blob["feats"].shape[0] == len(part) and blob.get("tag") == tag:
            print(f"[cache] {source}")
            return part, blob["feats"].to(device), blob["captions"]

    part, feats, captions = _encode_and_cache(model, proc, part, source, tag, device)
    state = {"source": source, "root": str(folder)}
    with open(os.path.join(bootstrap.RESULTS, f"{source}.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    return part, feats, captions


PAGE = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<title>Flickr30k 图文检索 · CLIP 文本侧微调</title>
<style>
 :root { color-scheme: dark; }
 body { margin:0; padding:32px; background:#12141a; color:#e7e9ee;
        font-family:-apple-system,"Segoe UI",Roboto,"Microsoft YaHei",sans-serif; }
 h1 { font-size:20px; font-weight:600; margin:0 0 4px; }
 .sub { color:#8b90a0; font-size:13px; margin-bottom:22px; }
 form { display:flex; gap:10px; max-width:860px; }
 input[type=text] { flex:1; padding:13px 15px; border-radius:10px; border:1px solid #2b2f3a;
        background:#1a1d25; color:#e7e9ee; font-size:15px; outline:none; }
 input[type=text]:focus { border-color:#4f7cff; }
 button { padding:13px 22px; border-radius:10px; border:0; background:#4f7cff; color:#fff;
        font-size:15px; font-weight:600; cursor:pointer; }
 button:disabled { background:#2b3555; color:#8b90a0; cursor:default; }
 .hint { color:#6f7484; font-size:12px; margin-top:10px; }
 #grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(210px,1fr));
        gap:16px; margin-top:26px; max-width:1400px; }
 .card { background:#1a1d25; border:1px solid #232733; border-radius:12px; overflow:hidden; }
 .card img { width:100%; height:170px; object-fit:cover; display:block; }
 .meta { padding:9px 11px; font-size:12px; color:#8b90a0; }
 .score { color:#7ee0a8; font-weight:600; }
 .caps { padding:0 11px 11px; font-size:12px; color:#a9aebd; line-height:1.45; }
 .caps li { margin:2px 0; }
 .caps ul { margin:6px 0 0; padding-left:15px; }
 .caprow { display:flex; align-items:center; gap:12px; margin-top:8px; padding:8px 12px;
           background:#1a1d25; border:1px solid #232733; border-radius:10px; max-width:1100px; font-size:13px; }
 .caprow .thumb { width:56px; height:56px; object-fit:cover; border-radius:6px; flex:none; }
</style></head><body>
<h1>Flickr30k 图文检索</h1>
<div class="sub">冻结 CLIP 视觉塔，文本侧 LoRA + 2048 缓存负样本</div>
<div class="sub" id="gallery">{{GALLERY}}</div>
<form id="f"><input id="q" type="text" placeholder="a woman in a pink coat walking a dog" autocomplete="off">
<button id="b">文搜图</button></form>
<div class="hint">示例：two boys riding bicycles · a dog jumping into water · people sitting at a cafe</div>
<div class="hint" style="margin-top:14px">
  或者上传一张图，检索最匹配的描述（图搜文）：
  <input type="file" id="fimg" accept="image/*" style="margin-left:6px;color:#8b90a0">
</div>
<div id="grid"></div>
<div id="caps"></div>
<script>
const f=document.getElementById('f'),q=document.getElementById('q'),b=document.getElementById('b'),
      g=document.getElementById('grid'),caps=document.getElementById('caps'),fi=document.getElementById('fimg');
f.addEventListener('submit',async e=>{
  e.preventDefault(); const text=q.value.trim(); if(!text) return;
  b.disabled=true; g.innerHTML=''; caps.innerHTML='';
  try{
    const r=await fetch('/api/search?k=8&q='+encodeURIComponent(text));
    const d=await r.json();
    if(d.error){ g.innerHTML='<div class="hint">'+d.error+'</div>'; return; }
    g.innerHTML=d.results.map(({score,img_url,captions})=>`
      <div class="card"><img src="${img_url}" loading="lazy">
        <div class="meta"><span class="score">${score.toFixed(3)}</span> cosine</div>
        <div class="caps"><ul>${captions.map(c=>'<li>'+c+'</li>').join('')}</ul></div>
      </div>`).join('');
  }catch(err){ g.innerHTML='<div class="hint">请求失败：'+err+'</div>'; }
  finally{ b.disabled=false; }
});
fi.addEventListener('change',async e=>{
  const file=e.target.files[0]; if(!file) return;
  g.innerHTML=''; caps.innerHTML='<div class="hint">正在检索…</div>';
  try{
    const buf=await file.arrayBuffer();
    const r=await fetch('/api/search_by_image?k=5',
      {method:'POST',headers:{'Content-Type':file.type||'application/octet-stream'},body:buf});
    const d=await r.json();
    if(d.error){ caps.innerHTML='<div class="hint">'+d.error+'</div>'; return; }
    caps.innerHTML='<div class="hint">这张图最匹配的 '+d.results.length+' 条描述：</div>'+
      d.results.map(x=>`<div class="caprow"><span class="score">${x.score.toFixed(3)}</span>
        <img class="thumb" src="${x.img_url}"><span>${x.caption}</span></div>`).join('');
  }catch(err){ caps.innerHTML='<div class="hint">请求失败：'+err+'</div>'; }
});
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # keep the console clean

    def _send(self, code, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/search_by_image":
            return self._send(404, json.dumps({"error": "not found"}))
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 25_000_000:
            return self._send(400, json.dumps({"error": "empty or oversized upload"}))
        raw = self.rfile.read(length)
        try:
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            return self._send(400, json.dumps({"error": "unsupported image file"}))
        k = min(int(parse_qs(parsed.query).get("k", ["5"])[0]), 20)
        with torch.no_grad():
            feat = clip_utils.encode_images(STATE["model"], STATE["proc"], [image])
            scores, idx = (feat @ STATE["cap_feats"].T)[0].topk(k)
        results = [
            {
                "score": float(s),
                "caption": STATE["flat_caps"][int(i)],
                "img_url": f"/img/{STATE['cap2img'][int(i)]}",
            }
            for s, i in zip(scores.tolist(), idx.tolist())
        ]
        return self._send(200, json.dumps({"results": results, "size": list(image.size)}))

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            return self._send(200, PAGE.replace("{{GALLERY}}", STATE.get("source", "")), "text/html; charset=utf-8")
        if parsed.path == "/api/status":
            return self._send(200, json.dumps({
                "model": STATE["tag"], "split": STATE["split"], "source": STATE.get("source"),
                "gallery": len(STATE["part"]), "image_size": STATE["image_size"],
            }))
        if parsed.path == "/api/search":
            query = parse_qs(parsed.query).get("q", [""])[0].strip()
            k = min(int(parse_qs(parsed.query).get("k", ["8"])[0]), 32)
            if not query:
                return self._send(400, json.dumps({"error": "empty query"}))
            with torch.no_grad():
                feats = clip_utils.encode_text(STATE["model"], STATE["proc"], [query])
                scores, idx = (feats @ STATE["feats"].T)[0].topk(k)
            results = [
                {
                    "score": float(s),
                    "img_url": f"/img/{int(i)}",
                    "captions": STATE["captions"][int(i)][:3],
                }
                for s, i in zip(scores.tolist(), idx.tolist())
            ]
            return self._send(200, json.dumps({"query": query, "results": results}))
        if parsed.path.startswith("/img/"):
            try:
                n = int(parsed.path.rsplit("/", 1)[-1])
                path = STATE["part"].iloc[n]["img_path"]
                with open(path, "rb") as f:
                    data = f.read()
            except (ValueError, IndexError, OSError):
                return self._send(404, b"not found", "text/plain")
            ctype = CONTENT_TYPES.get(os.path.splitext(path)[1].lower(), "application/octet-stream")
            return self._send(200, data, ctype)
        return self._send(404, json.dumps({"error": "not found"}))


def free_port(host, preferred):
    for port in [preferred, *range(preferred + 1, preferred + 20)]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--split", default="test", choices=["test", "val", "train", "all"])
    ap.add_argument("--images", default=None,
                    help="index a folder of your own images instead of a Flickr30k split")
    ap.add_argument("--tag", default="u12q2048_s0")
    args = ap.parse_args()

    model, proc = clip_utils.load_clip(bootstrap.CLIP_DIR)
    ckpt = os.path.join(bootstrap.CHECKPOINTS, f"{args.tag}.pt")
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float().to("cuda") for k, v in state.items()}, strict=False)
        print(f"[model] {args.tag}")
    else:
        print(f"[warn] no checkpoint {ckpt}; serving the zero-shot model")
    model.eval()

    if args.images:
        part, feats, captions = build_from_folder(model, proc, args.images, args.tag)
        source = f"folder · {len(part)} images"
    else:
        part, feats, captions = build_from_dataset(model, proc, args.split, args.tag)
        source = f"Flickr30k {args.split} · {len(part)} images"

    STATE.update(model=model, proc=proc, part=part, feats=feats, captions=captions,
                 tag=args.tag, split=args.split, image_size=224, source=source)

    # Image->text direction needs every caption as a vector; the gallery here is
    # small (5k captions for the test split), so encode once at startup.
    import time

    t0 = time.time()
    flat_caps, cap2img = [], []
    for img_idx, caps in enumerate(captions):
        for cap in caps:
            flat_caps.append(cap)
            cap2img.append(img_idx)
    STATE["flat_caps"] = flat_caps
    STATE["cap2img"] = cap2img
    STATE["cap_feats"] = clip_utils.encode_text(model, proc, flat_caps, device="cuda")
    print(f"[captions] encoded {len(flat_caps)} captions in {time.time() - t0:.1f}s", flush=True)

    port = free_port(args.host, args.port)
    server = ThreadingHTTPServer((args.host, port), Handler)
    print(f"serving {len(part)} images on http://{args.host}:{port}  (model {args.tag})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
