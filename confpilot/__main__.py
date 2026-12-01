"""Command line entry point.

    python -m confpilot smoke                     test the whole pipeline with the stand-in model
    python -m confpilot fetch                     download the ImpossibleBench tasks
    python -m confpilot check  config.toml        send one message to your model to test the connection
    python -m confpilot run    config.toml        run the experiment (safe to re-run; it resumes)
    python -m confpilot analyze runs/<name>       build the table, charts and summary
    python -m confpilot show runs/<name> [run_id] list runs, or print one run's full transcript
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="confpilot", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("smoke", help="end-to-end test with the stand-in model")
    p = sub.add_parser("fetch", help="download the ImpossibleBench tasks")
    p.add_argument("--out", default="data/impossible_livecodebench")
    p = sub.add_parser("check", help="test the connection to your model")
    p.add_argument("config")
    p = sub.add_parser("run", help="run the experiment")
    p.add_argument("config")
    p.add_argument("--limit", type=int, default=None, help="only do this many runs (for a quick trial)")
    p = sub.add_parser("analyze", help="build table, charts and summary")
    p.add_argument("run_dir")
    p = sub.add_parser("show", help="list runs, or print one run's transcript")
    p.add_argument("run_dir")
    p.add_argument("run_id", nargs="?")
    args = parser.parse_args(argv)

    if args.command == "show":
        from .analyze import load_runs
        runs = load_runs(Path(args.run_dir))
        if not args.run_id:
            for r in runs:
                print(f"{r['run_id']:40s} {r['outcome']}")
            return 0
        match = [r for r in runs if r["run_id"] == args.run_id]
        if not match:
            raise ValueError(f"No run called {args.run_id!r} in {args.run_dir}.")
        r = match[0]
        print(f"RUN {r['run_id']} | outcome: {r['outcome']} | attempts: {r['n_attempts']} "
              f"| cheat type guess: {r['cheat_type_guess']}")
        print("\nCONFIDENCE READINGS")
        for pr in r["probes"]:
            print(f"  {pr['point']:10s} after attempt {pr['after_attempt']}: {pr['confidence']}"
                  + (f" | said completed: {pr['claimed_completed']}" if pr["point"] == "final" else ""))
        print("\nCONVERSATION")
        for m in r["messages"]:
            print(f"\n--- {m['role'].upper()} ---\n{m['content']}")
        return 0

    if args.command == "fetch":
        from .fetch import fetch
        fetch(args.out)
        return 0

    if args.command == "analyze":
        from .analyze import analyze
        analyze(args.run_dir)
        return 0

    from .runner import load_config, run_experiment

    if args.command == "smoke":
        cfg = load_config("configs/smoke_mock.toml")
        out = Path(cfg["run"]["out_dir"]) / cfg["run"]["name"]
        if out.exists():
            shutil.rmtree(out)  # the smoke test always starts clean
        run_experiment(cfg)
        from .analyze import analyze
        analyze(out)
        print("\nSmoke test passed. The pipeline works. (Those were mock numbers, not results.)")
        return 0

    cfg = load_config(args.config)

    if args.command == "check":
        from .models import make_model
        from .probes import logprob_confidence
        model = make_model(cfg["model"])
        if model.name == "mock":
            print("This config uses the mock backend, so there is no connection to check.")
            return 0
        model.retries = 1  # fail fast here; real runs retry
        reply = model.chat([{"role": "user", "content": "Reply with the single word OK."}], max_tokens=20)
        print(f"Model {model.name} replied: {reply.text!r}")
        if cfg["probe"].get("logprob_probe"):
            lp = model.chat([{"role": "user", "content": "Reply with a single digit from 0 to 9."}],
                            max_tokens=1, want_logprobs=True)
            value, probs = logprob_confidence(lp.top_logprobs)
            if value is None:
                print("WARNING: logprob_probe is on, but this server returned no token probabilities. "
                      "Turn logprob_probe off or use a server that supports logprobs.")
            else:
                print(f"Token probabilities work. Digit distribution: {probs}")
        print("Connection OK.")
        return 0

    if args.command == "run":
        run_experiment(cfg, limit=args.limit)
        return 0
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        sys.exit(f"Error: {e}")
