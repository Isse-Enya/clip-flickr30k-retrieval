"""Shared path setup for every script in this project.

Import this FIRST, before torch/transformers:

    import bootstrap  # noqa: F401

Extra packages live in ./.pylibs, installed by install_deps.py (pip is unusable
in this sandbox). The directory is appended rather than prepended so the CUDA
build of torch from the conda env always wins over anything else on the path.
"""

import os
import sys

# This env ships two OpenMP runtimes (torch's and MKL's); importing torch together
# with matplotlib aborts the process unless the duplication is tolerated.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.abspath(__file__))
DEPS = os.path.join(ROOT, ".pylibs")

DATA = os.path.join(ROOT, "data")
IMAGES = os.path.join(DATA, "flickr30k-images")
ANNOTATIONS = os.path.join(DATA, "flickr_annotations_30k.csv")
CLIP_DIR = os.path.join(ROOT, "models", "clip-vit-base-patch32")

RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(RESULTS, "figures")
RECORDS = os.path.join(RESULTS, "records")
CHECKPOINTS = os.path.join(RESULTS, "checkpoints")

for _p in (DATA, RESULTS, FIGURES, RECORDS, CHECKPOINTS):
    os.makedirs(_p, exist_ok=True)

if os.path.isdir(DEPS) and DEPS not in sys.path:
    sys.path.append(DEPS)


def describe():
    import torch

    print(f"root        {ROOT}")
    print(f"torch       {torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu         {torch.cuda.get_device_name(0)}")
