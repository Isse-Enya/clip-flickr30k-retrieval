"""Browse a WD14-tagged illustration library in the browser.

A single stdlib HTTP server: facet sidebar (characters, series, bookmark tier,
rating), a lazy-loaded thumbnail grid, and Chinese tag search sharing the alias
table used by tag_search.py.

    python gallery_server.py --images samples_pixiv --tags tagged/pixiv_all/tags.json
    python gallery_server.py --images "D:\\Desktop\\1" --tags tagged/user1/tags.json

Thumbnails are generated on first request and cached under results/thumbs/.
"""

import argparse
import csv
import json
import os
import re
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import bootstrap  # noqa: F401  (path setup)

from PIL import Image

import query_resolver as Q

STATE = {}
ALIASES = os.path.join(bootstrap.ROOT, "vocab", "tag_aliases.csv")
THUMBS = os.path.join(bootstrap.RESULTS, "thumbs")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
TIER_BUCKETS = [(10000, "≥10000"), (5000, "≥5000"), (1000, "≥1000"), (500, "≥500"), (0, "无标注")]


def load_aliases():
    zh2tag = {}
    if os.path.exists(ALIASES):
        with open(ALIASES, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                zh2tag[row["zh"]] = row["tag"]
    return zh2tag


def series_of(character_tag):
    m = re.search(r"_\(([^)]+)\)$", character_tag)
    return m.group(1) if m else None


def load_library(images, tags_path):
    records = json.load(open(tags_path, encoding="utf-8"))
    quality_path = os.path.join(images, "quality.json")
    quality = json.load(open(quality_path, encoding="utf-8")) if os.path.exists(quality_path) else {}

    items = []
    for rec in records:
        name = rec["file"]
        path = os.path.join(images, name)
        if not os.path.exists(path):
            continue
        chars = [c["tag"] for c in rec.get("character", [])]
        rating = rec["rating"][0]["tag"] if rec.get("rating") else "unknown"
        q = quality.get(name, {})
        items.append({
            "file": name,
            "path": path,
            "tags": [t["tag"] for t in rec.get("general", [])],
            "chars": chars,
            "series": sorted({s for s in (series_of(c) for c in chars) if s}),
            "rating": rating,
            "tier": int(q.get("tier", 0)),
        })

    chars = Counter(c for it in items for c in it["chars"])
    series = Counter(s for it in items for s in it["series"])
    ratings = Counter(it["rating"] for it in items)
    tags = Counter(t for it in items for t in it["tags"])
    tiers = Counter()
    for it in items:
        for threshold, label in TIER_BUCKETS:
            if it["tier"] >= threshold:
                tiers[label] += 1
                break
    return items, {"characters": chars, "series": series, "ratings": ratings, "tags": tags, "tiers": tiers}


PAGE = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<title>ACG 图库</title>
<style>
 :root{color-scheme:dark}
 *{box-sizing:border-box}
 body{margin:0;display:flex;height:100vh;background:#101218;color:#e6e9f0;
      font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
 aside{width:250px;flex:none;overflow-y:auto;padding:16px;background:#151821;border-right:1px solid #232733}
 main{flex:1;overflow-y:auto;padding:16px 20px}
 h1{font-size:15px;margin:0 0 12px;font-weight:600}
 h2{font-size:12px;color:#7d8497;margin:16px 0 6px;letter-spacing:.05em}
 .facet{display:flex;justify-content:space-between;padding:3px 6px;border-radius:6px;font-size:13px;cursor:pointer}
 .facet:hover{background:#1d2230}
 .facet.on{background:#2b3a66;color:#cfe0ff}
 .facet span{color:#6f7689;font-size:11px}
 input[type=text]{width:100%;padding:9px 11px;border-radius:8px;border:1px solid #2a2f3d;
      background:#171b24;color:#e6e9f0;outline:none}
 input[type=text]:focus{border-color:#4f7cff}
 #grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px;margin-top:14px}
 .card{position:relative;border-radius:10px;overflow:hidden;background:#171b24;cursor:zoom-in}
 .card img{width:100%;height:250px;object-fit:cover;display:block}
 .badge{position:absolute;top:6px;right:6px;background:#000a;padding:2px 6px;border-radius:6px;font-size:10px}
 .meta{position:absolute;left:0;right:0;bottom:0;padding:5px 7px;font-size:10px;color:#c8cede;
       background:linear-gradient(transparent,#000c)}
 #count{color:#7d8497;font-size:12px;margin-top:10px}
 #modal{position:fixed;inset:0;background:#000d;display:none;align-items:center;justify-content:center;z-index:9}
 #modal img{max-width:92vw;max-height:92vh}
 .pill{display:inline-block;padding:2px 7px;margin:2px 3px 0 0;border-radius:10px;background:#1f2533;
       font-size:11px;color:#9aa3b8}
</style></head><body>
<aside>
  <h1>ACG 图库</h1>
  <input id="q" type="text" placeholder="中文或英文标签，如 双马尾">
  <div id="facets"></div>
</aside>
<main>
  <div id="count"></div>
  <div id="hint" style="color:#7f8798;font-size:12px;margin-top:6px;line-height:1.7"></div>
  <div id="grid"></div>
</main>
<div id="modal"><img id="big"></div>
<script>
const state={char:null,series:null,tier:null,rating:null,q:''};
const el=id=>document.getElementById(id);
function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
async function boot(){
  const s=await (await fetch('/api/state')).json();
  const box=el('facets');
  const section=(title,obj,key,limit)=>{
    if(!obj.length) return '';
    const rows=obj.slice(0,limit).map(([name,n])=>
      `<div class="facet${state[key]===name?' on':''}" data-k="${key}" data-v="${esc(name)}">
         <span style="color:inherit">${esc(name)}</span><span>${n}</span></div>`).join('');
    return `<h2>${title}</h2>${rows}`;
  };
  box.innerHTML=
    section('角色',s.characters,'char',40)+
    section('作品',s.series,'series',20)+
    section('收藏档位',s.tiers,'tier',10)+
    section('分级',s.ratings,'rating',10);
  box.querySelectorAll('.facet').forEach(n=>n.onclick=()=>{
    const k=n.dataset.k,v=n.dataset.v;
    state[k]=state[k]===v?null:v;
    boot();load();
  });
  load();
}
async function load(){
  const p=new URLSearchParams({q:state.q,char:state.char||'',series:state.series||'',
    tier:state.tier||'',rating:state.rating||'',limit:300});
  const d=await (await fetch('/api/list?'+p)).json();
  el('count').textContent=`${d.total} 张（显示 ${d.items.length}）`;
  const r=d.resolution||{resolved:[],unresolved:[],suggestions:[]};
  el('hint').innerHTML=r.resolved.map(x=>
      `${esc(x.token)} → <span class="pill">${x.tags.slice(0,4).map(esc).join('</span> <span class="pill">')}</span>`
    ).join(' &nbsp; ')
    + (r.unresolved.length?`<br>未识别：${r.unresolved.map(esc).join('、')}`
        + (r.suggestions.length?`　库里相近的：${r.suggestions.slice(0,6).map(esc).join('、')}`:''):'');
  el('grid').innerHTML=d.items.map(it=>`
    <div class="card" data-f="${esc(it.file)}">
      <img loading="lazy" src="/thumb/${encodeURIComponent(it.file)}">
      ${it.tier?`<div class="badge">${it.tier>=1000?it.tier+'★':it.tier}</div>`:''}
      <div class="meta">${esc((it.chars[0]||it.series[0]||it.rating))}</div>
    </div>`).join('');
  el('grid').querySelectorAll('.card').forEach(c=>c.onclick=()=>{
    el('big').src='/img/'+encodeURIComponent(c.dataset.f);
    el('modal').style.display='flex';
  });
}
el('modal').onclick=()=>{el('modal').style.display='none'};
let timer=null;
el('q').oninput=e=>{clearTimeout(timer);timer=setTimeout(()=>{state.q=e.target.value.trim();load()},250)};
boot();
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def _facets(self):
        st = STATE
        return {
            "characters": st["facets"]["characters"].most_common(),
            "series": st["facets"]["series"].most_common(),
            "ratings": st["facets"]["ratings"].most_common(),
            "tiers": sorted(st["facets"]["tiers"].items(), key=lambda kv: -int(re.sub(r"\D", "", kv[0]) or 0)),
        }

    def do_GET(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        if parsed.path == "/":
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if parsed.path == "/api/state":
            return self._send(200, json.dumps(self._facets()))
        if parsed.path == "/api/list":
            return self._send(200, json.dumps(self._list(qs)))
        if parsed.path.startswith("/thumb/") or parsed.path.startswith("/img/"):
            return self._image(parsed)
        return self._send(404, json.dumps({"error": "not found"}))

    def _list(self, qs):
        items = STATE["items"]
        char = qs.get("char", [""])[0]
        series = qs.get("series", [""])[0]
        tier = qs.get("tier", [""])[0]
        rating = qs.get("rating", [""])[0]
        query = qs.get("q", [""])[0].strip()
        limit = min(int(qs.get("limit", ["300"])[0]), 1000)

        sel = items
        if char:
            sel = [it for it in sel if char in [c.split("_(")[0] or c for c in it["chars"]] or char in it["chars"]]
        if series:
            sel = [it for it in sel if series in it["series"]]
        if rating:
            sel = [it for it in sel if it["rating"] == rating]
        if tier:
            need = int(re.sub(r"\D", "", tier) or 0)
            sel = [it for it in sel if (it["tier"] >= need if need else it["tier"] == 0)]

        tokens = []
        resolution = {"resolved": [], "unresolved": [], "suggestions": []}
        if query:
            resolution = Q.resolve(query, STATE["vocab"], STATE["zh2tag"])
            for entry in resolution["resolved"]:
                tokens.append(entry["tags"])
            for tags in tokens:
                # OR within a token ("白丝" matches white_thighhighs or white_pantyhose),
                # AND across tokens
                sel = [it for it in sel if any(t in it["tags"] or t in it["chars"] for t in tags)]

        sel = sorted(sel, key=lambda it: (-it["tier"], it["file"]))
        return {
            "total": len(sel),
            "tokens": tokens,
            "resolution": resolution,
            "items": [{k: it[k] for k in ("file", "tier", "chars", "series", "rating")} for it in sel[:limit]],
        }

    def _image(self, parsed):
        name = unquote(parsed.path.split("/", 2)[-1])
        rec = STATE["by_file"].get(name)
        if not rec:
            return self._send(404, b"not found", "text/plain")
        if parsed.path.startswith("/thumb/"):
            os.makedirs(THUMBS, exist_ok=True)
            thumb = os.path.join(THUMBS, os.path.splitext(name)[0] + "_400.jpg")
            if not os.path.exists(thumb):
                with Image.open(rec["path"]) as im:
                    im = im.convert("RGB")
                    im.thumbnail((400, 400), Image.Resampling.LANCZOS)
                    im.save(thumb, quality=88)
            path, ctype = thumb, "image/jpeg"
        else:
            path = rec["path"]
            ctype = "image/png" if path.lower().endswith(".png") else "image/jpeg"
        with open(path, "rb") as f:
            return self._send(200, f.read(), ctype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=os.path.join(bootstrap.ROOT, "samples_pixiv"))
    ap.add_argument("--tags", default=os.path.join(bootstrap.ROOT, "tagged", "pixiv_all", "tags.json"))
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    items, facets = load_library(args.images, args.tags)
    vocab = {t for it in items for t in it["tags"]}
    STATE.update(items=items, facets=facets, by_file={it["file"]: it for it in items},
                 zh2tag=load_aliases(), vocab=vocab)
    print(f"library: {len(items)} images, {len(facets['characters'])} characters, "
          f"{len(facets['series'])} series", flush=True)
    print(f"serving on http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
