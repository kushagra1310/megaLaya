"""Support-ticket triage on a GLiDE server: routes, prioritises and flags each incoming ticket.

Each ticket (tickets.jsonl: synthetic tickets for a made-up outdoor-gear shop with a developer
API) is sent as the System One `state`, with seven typed questions: which team, what the customer
wants, priority, sentiment, whether to escalate today, churn risk, and whether a help-centre
article can answer it. That is seven forward passes per ticket, batched by the server.

    uv run --group demo python -m megalaya.demo.triage [--url http://127.0.0.1:8000]
        [--concurrency 1] [--repeat 1] [--compare http://127.0.0.1:8001] [--json out.json]
    uv run python -m megalaya.demo.triage --diff engine.json torch.json

--concurrency N sends N tickets at a time (the server batches concurrent requests together);
--compare sends the same tickets to a second server (e.g. GLiDE's own PyTorch runtime) and reports
how often the answers agree and each server's latency.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TICKETS = Path(__file__).with_name("tickets.jsonl")

QUESTIONS = {
    "team": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": {
            "billing": "Charges, refunds, invoices, payment methods, plans and pricing",
            "shipping": "Deliveries, tracking, lost, late, damaged or wrong items, returns logistics",
            "technical": "Bugs, outages, API, integrations, app crashes, login and SSO problems",
            "security": "Account compromise, suspicious access, data protection and privacy requests",
            "sales": "New purchases, quotes, upgrades, seats, contracts and procurement",
            "general": "Product questions, how-to questions, feedback and anything else",
        },
    },
    "intent": {
        "type": "choice",
        "instructions": "What does the customer want?",
        "criteria": {
            "refund": "Get money back",
            "replacement": "Get a correct or undamaged item sent",
            "cancel": "Cancel an order, subscription or account",
            "track": "Find out where an order is",
            "fix": "Get a problem with the service fixed",
            "information": "Get an answer to a question",
            "purchase": "Buy more or upgrade",
            "feedback": "Share praise, a complaint or a suggestion",
        },
    },
    "priority": {
        "type": "score",
        "instructions": "What priority should this ticket get?",
        "criteria": [
            "low: a question or feedback, no impact",
            "normal: the customer is inconvenienced",
            "high: the customer has lost money, time or access",
            "critical: an outage, a security incident, or many users or orders blocked",
        ],
    },
    "sentiment": {
        "type": "score",
        "instructions": "How does the customer feel?",
        "criteria": ["angry", "frustrated", "neutral", "happy"],
    },
    "escalate": {"type": "noul", "instructions": "Should a senior agent or engineer handle this today?"},
    "churn_risk": {"type": "noul", "instructions": "Is there a real risk that this customer leaves or stops paying?"},
    "self_serve": {
        "type": "noul",
        "instructions": "Can a standard help-centre article fully resolve this, with no agent action on the account?",
    },
}


def tickets():
    return [json.loads(line) for line in TICKETS.read_text().splitlines() if line.strip()]


def state(ticket):
    """The ticket as the request's state (JSON; GLiDE serialises it into the prompt)."""
    return {k: v for k, v in ticket.items() if k != "id"}


def post(url, body, timeout=600):
    req = urllib.request.Request(url.rstrip("/") + "/v1/systemone", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    out["client_ms"] = (time.perf_counter() - t) * 1e3
    return out


def summary(ans):
    """One ticket's answers as a short triage record."""
    a = ans["answers"]
    return {
        "team": a["team"]["choice"],
        "intent": a["intent"]["choice"],
        "priority": ["low", "normal", "high", "critical"][a["priority"]["score"]],
        "sentiment": ["angry", "frustrated", "neutral", "happy"][a["sentiment"]["score"]],
        "escalate": a["escalate"]["noul"] >= 0.5,
        "churn_risk": a["churn_risk"]["noul"] >= 0.5,
        "self_serve": a["self_serve"]["noul"] >= 0.5,
    }


def run(url, items, concurrency, repeat):
    """Sends every ticket `repeat` times, `concurrency` at a time. -> (responses of the last round,
    client latencies in ms, wall seconds)."""
    bodies = [{"state": state(t), "questions": QUESTIONS} for t in items]
    post(url, bodies[0])  # warm-up
    lat, out = [], None
    t = time.perf_counter()
    for _ in range(repeat):
        with ThreadPoolExecutor(concurrency) as pool:
            out = list(pool.map(lambda b: post(url, b), bodies))
        lat += [r["client_ms"] for r in out]
    return out, lat, time.perf_counter() - t


def engine_info(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/v1/engine", timeout=10) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001  (GLiDE's own server has no /v1/engine)
        return {}


def stats_line(name, lat, wall, n):
    q = statistics.quantiles(lat, n=20) if len(lat) > 1 else [lat[0]] * 19
    return (f"{name}: {len(lat)} tickets ({len(lat) * len(QUESTIONS)} questions) in {wall:.2f} s, "
            f"{len(lat) / wall:.1f} tickets/s; latency p50 {statistics.median(lat):.1f} ms, "
            f"p95 {q[18]:.1f} ms, mean {statistics.fmean(lat):.1f} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--compare", help="a second server to send the same tickets to")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--json", help="write every response here")
    ap.add_argument("--diff", nargs=2, metavar=("A.json", "B.json"),
                    help="compare two saved runs (--json) instead of sending tickets")
    args = ap.parse_args()

    if args.diff:
        a, b = (next(iter(json.loads(Path(f).read_text())["results"].values())) for f in args.diff)
        compare(a, b)
        return

    items = tickets()
    servers = [args.url] + ([args.compare] if args.compare else [])
    results = {}
    for url in servers:
        info = engine_info(url)
        out, lat, wall = run(url, items, args.concurrency, args.repeat)
        results[url] = {"backend": info.get("backend", "GLiDE runtime"), "responses": out, "latency_ms": lat, "wall_s": wall}

    first = results[args.url]
    print(f"{'ticket':7s} {'team':9s} {'intent':11s} {'priority':8s} {'sentiment':10s} esc churn self  ms  subject")
    for t, r in zip(items, first["responses"]):
        s = summary(r)
        flag = lambda b: " ✓ " if b else " · "  # noqa: E731
        print(f"{t['id']:7s} {s['team']:9s} {s['intent']:11s} {s['priority']:8s} {s['sentiment']:10s}"
              f"{flag(s['escalate'])}{flag(s['churn_risk'])}  {flag(s['self_serve'])}{r['latency_ms']:5.0f}  {t['subject'][:44]}")
    print()
    for url, res in results.items():
        print(stats_line(f"{res['backend']} ({url})", res["latency_ms"], res["wall_s"], len(items)))

    if args.compare:
        compare(results[args.url], results[args.compare])

    if args.json:
        Path(args.json).write_text(json.dumps({"tickets": items, "results": results}, indent=1))


def compare(first, second):
    """Answer agreement and latency between two runs' results (same tickets, same order)."""
    a, b = first["responses"], second["responses"]
    agree = {k: 0 for k in QUESTIONS}
    dprob = 0.0
    for ra, rb in zip(a, b):
        sa, sb = summary(ra), summary(rb)
        for k in QUESTIONS:
            agree[k] += sa[k] == sb[k]
        for k, qa in ra["answers"].items():
            qb = rb["answers"][k]
            if "probabilities" in qa:
                dprob = max(dprob, max(abs(qa["probabilities"][o] - qb["probabilities"][o]) for o in qa["probabilities"]))
            else:
                dprob = max(dprob, abs(qa["noul"] - qb["noul"]))
    n = len(a)
    print(f"\n{first['backend']}  vs  {second['backend']}")
    print("agreement: " + ", ".join(f"{k} {v}/{n}" for k, v in agree.items())
          + f"; largest probability difference {dprob:.3f}")
    la, lb = statistics.median(first["latency_ms"]), statistics.median(second["latency_ms"])
    print(f"median latency per ticket: {la:.1f} ms against {lb:.1f} ms ({lb / la:.2f}x)")
    ta, tb = (len(r["latency_ms"]) / r["wall_s"] for r in (first, second))
    print(f"throughput: {ta:.1f} against {tb:.1f} tickets/s ({ta / tb:.2f}x)")


if __name__ == "__main__":
    main()
