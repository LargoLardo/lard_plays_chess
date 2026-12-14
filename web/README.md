# Play the networks

A website for playing `small`, `rec2` and `plain2`. It is a static page (React,
Vite), and the networks run in the visitor's browser: on the GPU through WebGPU
when the browser has it, otherwise on the CPU with WebAssembly. Nothing runs on
a server.

## How it works

```mermaid
flowchart LR
  subgraph build["Vercel, on every push"]
    direction TB
    repo["this repo<br/>page and search code"] --> npm["npm run build"]
    release["fp16-weights release<br/>web-*.onnx networks"] --> npm
  end
  subgraph browser["The visitor's browser"]
    direction TB
    page["page"] -- "position, thinking time" --> search["search (MCTS)<br/>in a Web Worker"]
    search -- "batches of 32 positions" --> net["network<br/>GPU via WebGPU,<br/>or CPU via WebAssembly"]
    net -- "move odds, evaluations" --> search
    search -- "move, evaluation, expected line" --> page
  end
  build -- "static files,<br/>downloaded once, then cached" --> browser
```

- `scripts/export_onnx.py` (in the repository root) converts each network to ONNX,
  with 16-bit weights, and checks it against PyTorch.
- [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/) runs the network.
- `frontend/src/engine/` is the search, ported from `neurochess/mcts.py` with the
  same settings (batches of 32, no tree reuse), in a Web Worker. Given the same
  positions it visits the same nodes as the Python search and picks the same moves.
- A visitor downloads the runtime (7 MB compressed) and each network they play
  (10 to 29 MB) once. After that, the browser's cache keeps them.

On an M4 Pro the looped network searches about 2,000 positions a second on the GPU
and 400 to 500 on the CPU.

## Running it locally

```sh
cd web/frontend
npm install
npm run dev
```

Before starting, `npm run dev` and `npm run build` download any network missing
from `public/models` and check it against `models.json`. To use networks you
exported yourself instead:

```sh
python scripts/export_onnx.py --weights-dir weights/fp16 --out web/frontend/public/models
```

## Putting it online

`npm run build` writes the site to `web/frontend/dist`. Any static host works. It
must send these two headers, which let the CPU fallback use more than one thread:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

`frontend/vercel.json` sets them on [Vercel](https://vercel.com). Make a project
with `web/frontend` as its root directory, or run `npx vercel` in that directory.
