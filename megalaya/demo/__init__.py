"""GLiDE-0.4B served on julia-cuda: a drop-in for GLiDE's own runtime and HTTP server, and a demo app.

- engine.py   EngineGlide: GLiDE's runtime (prompts, tokenizer, answers) with the network replaced by
              julia-cuda's kernels.
- serve.py    the System One HTTP server (GLiDE's own glide.server) on either backend, plus a web page.
- triage.py   a support-ticket triage client: routes, prioritises and flags a stream of tickets, and
              compares two servers (answers and latency).
"""
