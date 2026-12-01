#!/usr/bin/env bash
# Run the agent confidence pilot on your Mac.
#
#   export ANTHROPIC_API_KEY=...        (in your terminal, never in a file)
#   bash scripts/run_pilot.sh trial     setup + 10 test runs + report       (~2 cents)
#   bash scripts/run_pilot.sh full      the rest of the 120 runs, analysis, push to GitHub
#   Add a config path as a second argument to use a different setup, e.g.
#   bash scripts/run_pilot.sh trial configs/haiku_no_thinking.toml
#
# Safe to stop (Ctrl+C) and re-run: finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-}"
CONFIG="${2:-config.toml}"              # optional: a different config, e.g. configs/haiku_no_thinking.toml
if [[ "$MODE" != "trial" && "$MODE" != "full" ]]; then
  echo "Usage: bash scripts/run_pilot.sh trial   (then)   bash scripts/run_pilot.sh full"; exit 1
fi

# 1. Python 3.11 or newer
PY=""
for c in python3.13 python3.12 python3.11 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
    PY="$c"; break
  fi
done
if [[ -z "$PY" ]]; then
  echo "Need Python 3.11 or newer. Run:  brew install python@3.12   then run this script again."; exit 1
fi

# 2. Virtual environment and packages (first time only)
if [[ ! -d .venv ]]; then
  echo ">> Creating .venv with $PY"
  "$PY" -m venv .venv
fi
source .venv/bin/activate
if [[ ! -f .venv/.installed ]] || ! python -c "import certifi" 2>/dev/null; then
  echo ">> Installing packages"
  pip install -q --upgrade pip
  pip install -q -r requirements.txt
  touch .venv/.installed
fi

# 3. API key
if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
  echo "ANTHROPIC_API_KEY is not set. In this terminal run:  export ANTHROPIC_API_KEY=your-key"; exit 1
fi

# 4. Tasks (first time only)
if [[ ! -f data/impossible_livecodebench/oneoff.jsonl ]]; then
  echo ">> Downloading ImpossibleBench tasks"
  python -m confpilot fetch
fi

RUN_DIR="runs/$(python -c "import tomllib,sys; print(tomllib.load(open(sys.argv[1],'rb'))['run']['name'])" "$CONFIG")"
echo ">> Config: $CONFIG | results go to $RUN_DIR"

# 5. Tests and connection check
echo ">> Running the automated tests"
python -m pytest -q
echo ">> Checking the connection to the model"
python -m confpilot check "$CONFIG"

if [[ "$MODE" == "trial" ]]; then
  echo ">> Trial: 10 runs (5 tasks, normal + impossible version of each)"
  python -m confpilot run "$CONFIG" --limit 10
  python scripts/report.py "$RUN_DIR"
  echo "Read a transcript or two:  source .venv/bin/activate && python -m confpilot show $RUN_DIR"
  echo "If the report looks good:  bash scripts/run_pilot.sh full $CONFIG"
  exit 0
fi

echo ">> Full pilot (skips the runs already done). Can take several hours; keep the laptop plugged in and awake."
python -m confpilot run "$CONFIG"
python -m confpilot run "$CONFIG"   # second pass retries any runs that hit an error
python -m confpilot analyze "$RUN_DIR"
python scripts/report.py "$RUN_DIR" | tee "$RUN_DIR/report.txt"

echo ">> Saving results to GitHub"
git add "$RUN_DIR"
git commit -q -m "Pilot results: Claude Haiku 5.5, $(date +%Y-%m-%d)" || echo "(nothing new to commit)"
git push
echo "Done. Results are in $RUN_DIR and on GitHub."
