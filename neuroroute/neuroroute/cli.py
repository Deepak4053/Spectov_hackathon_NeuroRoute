"""Terminal interface:  python -m neuroroute.cli ask "your question"
                       python -m neuroroute.cli eval --split test
"""
from __future__ import annotations

import argparse
import sys
import time

from .config import DOCS_DIR, load_settings
from .engine import FixedPipeline, NeuroRouteEngine
from .evaluation import compare, load_questions, run_eval, save_results, summarize
from .llm import make_backend
from .retrieval import Retriever


def _setup(backend: str | None):
    settings = load_settings(backend)
    return settings, Retriever.from_directory(DOCS_DIR), make_backend(settings)


def cmd_ask(args) -> int:
    settings, retriever, backend = _setup(args.backend)
    trace = NeuroRouteEngine(settings, retriever, backend).run(args.question)
    banner = "  [SIMULATED DEMO BACKEND]" if trace.simulated else ""
    print(f"\nTier: {trace.tier}   Route: {trace.plan.get('label', '')}{banner}")
    for n in trace.notes:
        print(f"  - {n}")
    print(f"\nAnswer: {trace.answer or '(none)'}")
    conf = f"{trace.confidence:.2f}" if trace.confidence is not None else "n/a"
    print(
        f"Status: {trace.status} ({trace.stop_reason})  confidence={conf}  "
        f"latency={trace.total_latency_s:.2f}s  calls={trace.total_calls}  cost=₹{trace.total_cost_usd * settings.usd_inr_rate:.4f}"
    )
    if trace.error:
        print(f"Error: {trace.error}")
    return 0


def cmd_eval(args) -> int:
    settings, retriever, backend = _setup(args.backend)
    questions = load_questions()
    if args.split != "all":
        questions = [q for q in questions if q.split == args.split]
    if args.limit:
        questions = questions[: args.limit]
    systems = {
        "neuroroute": NeuroRouteEngine(settings, retriever, backend).run,
        "fixed-large": FixedPipeline(settings, retriever, backend, "large").run,
    }
    if args.with_small:
        systems["fixed-small"] = FixedPipeline(settings, retriever, backend, "small").run
    if getattr(backend, "simulated", False):
        print("!! SIMULATED DEMO BACKEND: these numbers are NOT real model results. Add an API key for real runs.\n")

    rows = []
    started = time.perf_counter()
    for row in run_eval(questions, systems, delay_s=args.delay or settings.eval_delay_s):
        rows.append(row)
        mark = "✓" if row["correct"] else "✗"
        print(f"{mark} {row['id']} {row['system']:<12} {row['latency_s']:>6.2f}s ₹{row['cost_usd'] * settings.usd_inr_rate:.4f}  {row['question'][:60]}")
    summary = summarize(rows)
    print("\n" + summary.round(4).to_string(index=False))
    for baseline in [s for s in systems if s != "neuroroute"]:
        cmp_ = compare(summary, baseline)
        if cmp_:
            print(f"\nvs {baseline}: accuracy {cmp_['accuracy_delta_pts']:+.1f} pts, "
                  f"cost {cmp_['cost_change']:+.0%}" if cmp_["cost_change"] is not None else f"\nvs {baseline}: n/a")
    path = save_results(rows, {"split": args.split, "backend": settings.backend, "models": {k: v.model for k, v in settings.models.items()},
                               "simulated": bool(getattr(backend, "simulated", False)), "elapsed_s": time.perf_counter() - started})
    print(f"\nSaved: {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neuroroute")
    parser.add_argument("--backend", choices=["auto", "live", "demo"], default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.set_defaults(func=cmd_ask)
    ev = sub.add_parser("eval", help="run the evaluation set")
    ev.add_argument("--split", choices=["dev", "test", "all"], default="test")
    ev.add_argument("--limit", type=int, default=0)
    ev.add_argument("--delay", type=float, default=0.0, help="seconds to wait between questions (rate limits)")
    ev.add_argument("--with-small", action="store_true", help="also run the fixed small-model baseline")
    ev.set_defaults(func=cmd_eval)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
