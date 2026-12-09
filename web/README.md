# Play the networks

A website for playing `small`, `rec2` and `plain2`. `server/` is the engine API
(FastAPI). `frontend/` is the page (React, Vite).

## Running it locally

The 16-bit weights must be in `weights/fp16` (see the main README).

```sh
uv pip install --python .venv/bin/python fastapi uvicorn
(cd web/frontend && npm install && npm run build)
.venv/bin/python web/server/app.py --static web/frontend/dist
```

Then open http://127.0.0.1:8000. While working on the page, run `npm run dev` in
`web/frontend` instead; it sends `/api` to the server on port 8000.

## The API

Each request carries the whole game, so the server keeps no state.

- `GET /api/health` gives the device and the engines.
- `POST /api/move` with `{"engine": "rec2", "moves": ["e2e4", "c7c5"], "movetime": 1}`
  gives the engine's move, its evaluation, its expected line and the moves it
  weighed. Thinking time is capped at 4 s.

## Putting it online

`server/modal_app.py` deploys to [Modal](https://modal.com) on 4 CPU cores. If
`web/frontend/dist` exists, the site is served from the same address:

```sh
modal deploy web/server/modal_app.py
```

The server shuts down after five idle minutes, so the first move after a quiet
spell takes longer while it starts. To host the page somewhere else instead, such
as Vercel, build it with `VITE_API_BASE_URL` set to the Modal address and set
`ALLOWED_ORIGINS` on the server to the page's address.
