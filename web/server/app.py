"""HTTP API for playing the experiment's networks.

    python web/server/app.py --weights weights/fp16 --device cpu --static web/frontend/dist

GET  /api/health  device and readiness
POST /api/move    {"engine": "rec2", "moves": ["e2e4", ...], "movetime": 1.0}
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import MAX_MOVETIME, MAX_PLIES, NETWORKS, Engines  # noqa: E402


class MoveRequest(BaseModel):
    engine: str
    moves: list[str] = Field(default_factory=list, max_length=MAX_PLIES)
    movetime: float = 1.0


def create_app(weights_dir: str | Path, device: str | None = None,
               static_dir: str | Path | None = None) -> FastAPI:
    threads = os.getenv("TORCH_THREADS")
    if threads:
        import torch
        torch.set_num_threads(int(threads))

    engines = Engines(weights_dir, device)
    app = FastAPI(title="lard_plays_chess", docs_url=None, redoc_url=None)
    app.add_middleware(CORSMiddleware, allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    @app.get("/api/health")
    def health():
        return {"status": "ok", "device": engines.device, "engines": list(NETWORKS),
                "max_movetime": MAX_MOVETIME}

    @app.post("/api/move")
    def move(request: MoveRequest):
        try:
            return engines.move(request.engine, request.moves, request.movetime)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    if static_dir:
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="site")
    return app


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", default="weights/fp16", help="folder with the full-*-218k.pt files")
    ap.add_argument("--device", default=None, help="cpu, mps or cuda (default: the fastest available)")
    ap.add_argument("--static", default=None, help="also serve the built site from this folder")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run(create_app(args.weights, args.device, args.static), host=args.host, port=args.port)
