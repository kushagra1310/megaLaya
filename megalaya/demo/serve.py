"""GLiDE-0.4B's System One HTTP server on julia-cuda (or on GLiDE's own PyTorch runtime).

    uv run --group demo python -m megalaya.demo.serve [--backend engine] [--path per-step] [--port 8000]

The server is GLiDE's own (`glide.server`: POST /v1/systemone, GET /health, micro-batching of
concurrent requests on one worker thread), so clients can't tell the backends apart except by
speed. Added here: GET / (a triage page for trying it by hand) and GET /v1/engine (the backend and
its counters).

--backend engine         julia-cuda's kernels (megalaya/demo/engine.py), the default
--backend torch          GLiDE's runtime as shipped: bf16 PyTorch, eager
--backend torch-compile  the same under torch.compile max-autotune (first requests compile)
--path                   engine only: per-step (the default, and the fastest on the RTX A500 for
                         every length), layer, mega, or auto: times the paths at startup (about two
                         minutes on the A500) and picks one per batch size, but it only times up to
                         1024 rows, while one batched ticket is about 2000 (on the A500 it was 7%
                         slower than per-step). Try it on other GPUs; compare with bench.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

PAGE = Path(__file__).with_name("page.html")


def build_app(model, max_batch, batch_wait_ms):
    from fastapi.responses import HTMLResponse

    from glide.server import Settings, create_app

    from megalaya.demo.triage import QUESTIONS, tickets

    s = Settings()
    s.max_batch, s.batch_wait_ms = max_batch, batch_wait_ms
    s.api_key = os.environ.get("GLIDE_API_KEY", "")
    app = create_app(model, s)

    page = (PAGE.read_text().replace("/*QUESTIONS*/null", json.dumps(QUESTIONS))
            .replace("/*TICKETS*/null", json.dumps(tickets())))

    @app.get("/", response_class=HTMLResponse)
    def index():
        return page

    @app.get("/v1/engine")
    def engine():
        return {"backend": model.backend, "stats": dict(model.stats)}

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=["engine", "torch", "torch-compile"], default="engine")
    ap.add_argument("--path", choices=["per-step", "layer", "mega", "auto"], default="per-step")
    ap.add_argument("--max-len", type=int, help="tokens per question prompt (default the model's 7999)")
    ap.add_argument("--no-batch", action="store_true", help="engine: run questions one at a time")
    ap.add_argument("--max-batch", type=int, default=16, help="requests per micro-batch")
    ap.add_argument("--batch-wait-ms", type=float, default=2.0, help="how long to wait to fill a micro-batch")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from megalaya.demo import engine

    if args.backend == "engine":
        model = engine.load(args.path, max_len=args.max_len, batch=not args.no_batch)
    else:
        model = engine.load_torch(max_len=args.max_len, compile=args.backend == "torch-compile")
    logging.getLogger("megalaya.demo").warning("serving %s on http://%s:%d", model.backend, args.host, args.port)

    import uvicorn

    uvicorn.run(build_app(model, args.max_batch, args.batch_wait_ms), host=args.host, port=args.port,
                workers=1, log_level="warning")


if __name__ == "__main__":
    main()
