"""Modal deployment of the engine API. From the repository root:

    (cd web/frontend && npm run build)   # optional: also serve the site itself
    modal deploy web/server/modal_app.py

The three networks' 16-bit weights (from the fp16-weights release) must be in
weights/fp16. They are baked into the image, about 50 MB in all. If
web/frontend/dist exists, the built site is baked in too and served at /, so one
deploy gives a complete site; otherwise only /api is served, for a frontend
hosted elsewhere (set ALLOWED_ORIGINS to its address).

It runs on CPU: 4 cores search roughly 1,000-3,000 positions per second, more
than the 400 per move used in the experiments. For a GPU, add gpu="T4" below and
drop the CPU-only torch index.
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ["full-small-218k.pt", "full-rec2-218k.pt", "full-plain2-218k.pt"]

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy==2.5.5", "chess==1.11.2", "fastapi==0.165.2")
    .env({"TORCH_THREADS": "4", "MAX_MOVETIME": "4"})
    .add_local_dir(ROOT / "neurochess", "/root/neurochess", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "web" / "server", "/root/server", ignore=["**/__pycache__"])
)
SITE = ROOT / "web" / "frontend" / "dist"
if SITE.is_dir():
    image = image.add_local_dir(SITE, "/root/site")
for name in WEIGHTS:
    image = image.add_local_file(ROOT / "weights" / "fp16" / name, f"/weights/{name}")

app = modal.App("lard-plays-chess")


@app.function(
    image=image,
    cpu=4.0,
    memory=2048,
    max_containers=3,     # caps the cost: at most three machines at once
    scaledown_window=300,  # shut down after five idle minutes
    timeout=120,
)
@modal.concurrent(max_inputs=4)  # searches still run one at a time per machine
@modal.asgi_app()
def web():
    import sys

    sys.path.insert(0, "/root/server")
    from app import create_app

    site = Path("/root/site")
    return create_app("/weights", device="cpu", static_dir=site if site.is_dir() else None)
