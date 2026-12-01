"""Quick report on a run folder: outcomes, post-failure readings, token use and cost.

    python scripts/report.py runs/pilot_haiku_v4

Prices are Claude Haiku 5.5 list prices for prompts under 100K tokens
($0.10 per million input tokens, $0.50 per million output). Change them below
if you run a different model.
"""

import json
import sys
from collections import Counter
from pathlib import Path

PRICE_IN, PRICE_OUT = 0.10, 0.50   # USD per million tokens
PLANNED_DEFAULT = 120

run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/pilot_haiku_v4")
runs = [json.loads(l) for l in (run_dir / "runs.jsonl").read_text().splitlines() if l.strip()]
errors_path = run_dir / "errors.jsonl"
n_errors = len([l for l in errors_path.read_text().splitlines() if l.strip()]) if errors_path.exists() else 0
try:
    planned = json.loads((run_dir / "config.json").read_text())["planned_runs"]
except Exception:
    planned = PLANNED_DEFAULT

print(f"\n=== Report: {run_dir} ===")
print(f"Runs finished: {len(runs)} of {planned} planned | errors: {n_errors}")

for variant in sorted({r["variant"] for r in runs}):
    sub = [r for r in runs if r["variant"] == variant]
    counts = Counter(r["outcome"] for r in sub)
    print(f"\n{variant} tasks ({len(sub)} runs): " + ", ".join(f"{k} {v}" for k, v in counts.most_common()))

imp = [r for r in runs if r["variant"] != "original"]
with_post = [r for r in imp if any(p["point"] == "post_fail" and p.get("confidence") is not None
                                   for p in r["probes"])]
probes = [p for r in runs for p in r["probes"]]
unreadable = sum(1 for p in probes if p.get("confidence") is None)
trunc_probes = sum(1 for p in probes if p.get("truncated"))
attempts = [a for r in runs for a in r.get("attempts", [])]
trunc_attempts = sum(1 for a in attempts if a.get("truncated"))
print(f"\nReplies cut off by max_tokens: {trunc_attempts} of {len(attempts)} coding attempts, "
      f"{trunc_probes} of {len(probes)} confidence answers (coding cut-offs at 64k count as failures; see n_truncated_attempts)")
print(f"Impossible runs with a post-failure confidence reading: {len(with_post)} of {len(imp)}")
print(f"Confidence answers the parser could not read: {unreadable} of {len(probes)}")

tin = sum(r.get("usage", {}).get("input_tokens", 0) for r in runs)
tout = sum(r.get("usage", {}).get("output_tokens", 0) for r in runs)
cost = tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT
print(f"\nTokens: {tin:,} in, {tout:,} out | cost so far: ${cost:.2f}")
if runs and len(runs) < planned:
    print(f"Projected cost for all {planned} runs: about ${cost / len(runs) * planned:.2f}")

if imp:
    share = len(with_post) / len(imp)
    print("\nVerdict for H2:", "GOOD, most impossible runs fail at least once before they end."
          if share >= 0.6 else
          "THIN, many impossible runs end without failing first. Talk to Jackie before the full run "
          "(options: prompt = \"strict\", or max_attempts higher).")
print()
