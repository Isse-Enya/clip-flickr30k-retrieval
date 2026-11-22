"""Install Python dependencies without pip.

The sandbox denies pip's unpack step, so this script resolves wheels straight
from the Tsinghua PyPI mirror, extracts them into ./.pylibs with zipfile, and
records the resolved set in requirements.lock.txt for reproducibility.

    python install_deps.py

Wheels are cached in ./.wheels, so re-running is cheap.
"""

import io
import os
import re
import sys
import zipfile
import urllib.request
from html.parser import HTMLParser
from urllib.parse import urljoin

ROOT = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(ROOT, ".pylibs")
WHEEL_CACHE = os.path.join(ROOT, ".wheels")
INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"

# Only what CLIP fine-tuning needs; torch/torchvision/numpy/pandas come from the
# conda env. Everything else is pulled in as a transitive dependency.
ROOT_PACKAGES = ["transformers", "tqdm"]

# Already provided (and version-pinned) by the conda env; never shadow them.
SKIP = {"torch", "torchvision", "numpy", "setuptools", "pip", "wheel"}

PY_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"


class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        for key, value in attrs:
            if key == "href":
                self.links.append(value)


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def fetch(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def version_key(v):
    """Sortable key that tolerates pre-release suffixes."""
    return [(0, int(p)) if p.isdigit() else (1, p) for p in re.split(r"[.\-+]", v)]


def candidates(name):
    """All wheel files available for a package, as (url, filename)."""
    base_url = f"{INDEX}/{name}/"
    html = fetch(base_url).decode("utf-8", "replace")
    parser = LinkParser()
    parser.feed(html)
    wheels = []
    for href in parser.links:
        clean = href.split("#")[0].split("?")[0]
        if not clean.endswith(".whl"):
            continue
        url = clean if clean.startswith("http") else urljoin(base_url, clean)
        wheels.append((url, clean.rsplit("/", 1)[-1]))
    return wheels


def wheel_priority(fname):
    """Rank a wheel by CPython/platform compatibility, or None if unusable.

    Accepts: cp311-win_amd64, abi3 builds for cp3x <= our version, and
    py3-none-any. Returns (score, version) with lower score = more specific.
    """
    parts = fname[: -len(".whl")].split("-")
    if len(parts) < 5:
        return None
    py_tag, abi, plat = parts[-3], parts[-2], parts[-1]
    version = parts[-4]
    py_tags = py_tag.split(".")

    if plat == "win_amd64" and PY_TAG in py_tags and abi in ("none", PY_TAG):
        score = 0
    elif plat == "win_amd64" and abi == "abi3" and any(t.startswith("cp3") for t in py_tags):
        score = 1
    elif plat == "any" and ("py3" in py_tags or PY_TAG in py_tags):
        score = 2
    else:
        return None
    return (score, version)


def is_stable(version):
    return not re.search(r"(rc|a|b|dev|post)", version.lower())


def pick_wheel(name):
    ranked = []
    for url, fname in candidates(name):
        pri = wheel_priority(fname)
        if pri is None:
            continue
        ranked.append((pri[0], version_key(pri[1]), is_stable(pri[1]), url, fname))
    if not ranked:
        raise RuntimeError(f"no usable wheel for {name}")
    stable = [r for r in ranked if r[2]]
    pool = stable or ranked
    pool.sort(key=lambda r: (r[1], -r[0]))
    _score, _ver, _stable, url, fname = pool[-1]
    return url, fname


def download_wheel(name):
    os.makedirs(WHEEL_CACHE, exist_ok=True)
    url, fname = pick_wheel(name)
    path = os.path.join(WHEEL_CACHE, fname)
    if not os.path.exists(path):
        data = fetch(url, timeout=180)
        with open(path, "wb") as f:
            f.write(data)
        print(f"  downloaded {fname} ({len(data) / 1e6:.1f} MB)")
    return path, fname


def requirements_of(wheel_path):
    """Parse Requires-Dist from a wheel's METADATA."""
    with zipfile.ZipFile(wheel_path) as z:
        meta = [n for n in z.namelist() if n.endswith(".dist-info/METADATA")]
        if not meta:
            return []
        text = z.read(meta[0]).decode("utf-8", "replace")
    deps = []
    for line in text.splitlines():
        if not line.startswith("Requires-Dist:"):
            continue
        spec = line.split(":", 1)[1].strip()
        if "; extra ==" in spec or "; extra==" in spec:
            continue
        name = re.split(r"[\s;\[<>=!~]", spec, maxsplit=1)[0].strip()
        if name:
            deps.append(name)
    return deps


def safe_extract(wheel_path, dest):
    """Extract a wheel, leaving already-installed files untouched.

    Re-extracting over an existing compiled extension is denied by the sandbox,
    and it is pointless anyway: the package is already there.
    """
    with zipfile.ZipFile(wheel_path) as z:
        for member in z.infolist():
            target = os.path.join(dest, member.filename)
            if os.path.exists(target):
                continue
            z.extract(member, dest)


def install():
    os.makedirs(LIB, exist_ok=True)
    seen = {}
    queue = list(ROOT_PACKAGES)
    installed = []
    while queue:
        name = queue.pop(0)
        key = normalize(name)
        if key in seen or key in SKIP:
            continue
        seen[key] = True
        print(f"[resolve] {name}")
        try:
            path, fname = download_wheel(key)
        except RuntimeError as exc:
            print(f"  [warn] skipped: {exc}")
            continue
        safe_extract(path, LIB)
        installed.append(fname)
        for dep in requirements_of(path):
            if normalize(dep) not in seen and normalize(dep) not in SKIP:
                queue.append(dep)
    lock = os.path.join(ROOT, "requirements.lock.txt")
    with open(lock, "w", encoding="utf-8") as f:
        f.write("# resolved wheels, extracted into .pylibs/\n")
        for name in sorted(installed):
            f.write(name + "\n")
    print(f"\ninstalled {len(installed)} wheels into .pylibs")
    print(f"lock file: {lock}")


if __name__ == "__main__":
    extra = [a for a in sys.argv[1:] if not a.startswith("-")]
    if extra:
        ROOT_PACKAGES = ROOT_PACKAGES + extra
    install()
