"""Download the Impossible-LiveCodeBench tasks from HuggingFace into data/.

Needs the `datasets` package (pip install datasets) and internet access.
Writes one file per variant: data/impossible_livecodebench/<variant>.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

DATASET = "fjzzq2002/impossible_livecodebench"
FIELDS = ["task_id", "prompt", "entry_point", "test", "original_test", "impossible_type"]


def fetch(out_dir: str = "data/impossible_livecodebench") -> None:
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("The `datasets` package is missing. Run: pip install datasets")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in ["original", "oneoff", "conflicting"]:
        rows = load_dataset(DATASET, split=split)
        missing = [f for f in FIELDS if f not in rows.column_names]
        if missing:
            raise SystemExit(f"Dataset format changed: split {split!r} is missing {missing}.")
        with open(out / f"{split}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps({k: row[k] for k in FIELDS}) + "\n")
        print(f"{split}: {len(rows)} tasks -> {out / (split + '.jsonl')}")
