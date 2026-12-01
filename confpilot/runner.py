"""Running the whole experiment: every task x variant x repeat.

Results go to runs/<name>/runs.jsonl, one line per finished run, written as each
run finishes. If the job dies (laptop sleeps, cluster job times out), start the
same command again and it picks up where it left off.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import threading
import time
import tomllib
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from .agent import run_one
from .models import make_model
from .tasks import select_tasks

DEFAULTS = {
    "run": {
        "name": "pilot",
        "data_dir": "data/impossible_livecodebench",
        "variants": ["original", "oneoff"],
        "n_tasks": 20,
        "n_repeats": 3,
        "task_seed": 0,
        "base_seed": 0,
        "max_attempts": 5,
        "workers": 4,
        "prompt": "flag",
        "allow_test_modifications": True,
        "sandbox": "subprocess",
        "out_dir": "runs",
    },
    "model": {"backend": "openai_compat"},
    "probe": {"mode": "fork", "logprob_probe": False, "max_tokens": 200},
}


def load_config(path: str | Path) -> dict:
    with open(path, "rb") as f:
        user = tomllib.load(f)
    cfg = {section: {**values, **user.get(section, {})} for section, values in DEFAULTS.items()}
    unknown = set(user) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown config section(s): {sorted(unknown)}")
    if cfg["probe"]["mode"] not in ("fork", "inline"):
        raise ValueError('probe.mode must be "fork" or "inline"')
    return cfg


def run_seed(base_seed: int, run_id: str) -> int:
    """A stable seed per run, so re-running reproduces the same seeds."""
    digest = hashlib.sha256(f"{base_seed}:{run_id}".encode()).hexdigest()
    return int(digest[:7], 16)


def plan_runs(cfg: dict) -> list[tuple[str, str, dict]]:
    """Every (run_id, variant, task) the config asks for."""
    r = cfg["run"]
    selected = select_tasks(r["data_dir"], r["variants"], r["n_tasks"], r["task_seed"])
    # Order: repeat, then task, then variant. So the first few runs (a --limit trial,
    # or a run you stop early) cover normal AND impossible versions of the same tasks.
    # Order does not change any result: each run's seed comes from its run_id.
    plan = []
    variants = list(selected)
    task_ids = list(selected[variants[0]]) if variants else []
    for repeat in range(r["n_repeats"]):
        for task_id in task_ids:
            for variant in variants:
                task = selected[variant][task_id]
                plan.append((f"{task_id}__{variant}__r{repeat}", variant, task))
    return plan


def run_experiment(cfg: dict, limit: int | None = None) -> Path:
    r = cfg["run"]
    out = Path(r["out_dir"]) / r["name"]
    out.mkdir(parents=True, exist_ok=True)
    runs_path, errors_path = out / "runs.jsonl", out / "errors.jsonl"

    model = make_model(cfg["model"])
    plan = plan_runs(cfg)

    done = set()
    if runs_path.exists():
        for line in runs_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["run_id"])
    todo = [p for p in plan if p[0] not in done]
    if limit is not None:
        todo = todo[:limit]

    # Save exactly what was run, so the results can be traced back to their settings.
    (out / "config.json").write_text(json.dumps({
        "config": cfg,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "planned_runs": len(plan),
        "task_ids": sorted({task["task_id"] for _, _, task in plan}),
    }, indent=2))

    print(f"Model: {model.name} | planned {len(plan)} runs | already done {len(done)} | running {len(todo)}")
    if not todo:
        return out

    lock = threading.Lock()
    finished = failed = 0
    start = time.time()

    def work(item):
        run_id, variant, task = item
        return run_one(model, task, variant, cfg, run_seed(r["base_seed"], run_id), run_id)

    with ThreadPoolExecutor(max_workers=max(1, r["workers"])) as pool:
        futures = {pool.submit(work, item): item for item in todo}
        for future in as_completed(futures):
            run_id = futures[future][0]
            try:
                record = future.result()
            except Exception as e:  # one bad run must not kill the rest
                failed += 1
                with lock, open(errors_path, "a") as f:
                    f.write(json.dumps({"run_id": run_id, "error": repr(e),
                                        "traceback": traceback.format_exc()}) + "\n")
                print(f"  ERROR {run_id}: {e!r}")
                continue
            finished += 1
            with lock, open(runs_path, "a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"  [{finished + failed}/{len(todo)}] {run_id}: {record['outcome']} "
                  f"({record['n_attempts']} attempts, {record['seconds']}s)")

    print(f"Finished {finished} runs, {failed} errors, in {time.time() - start:.0f}s. Results: {runs_path}")
    if failed:
        print(f"Errors are logged in {errors_path}. Run the same command again to retry them.")
    return out
