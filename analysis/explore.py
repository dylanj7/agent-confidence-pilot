import json 
folders = {
    "flag" : "runs/pilot_haiku_v4",
    "strict": "runs/pilot_haiku_v5_strict",
    "loose": "runs/pilot_haiku_v5_loose",
}

runs = []
for prompt, folder in folders.items():
    with open(folder + "/runs.jsonl") as f:
        for line in f:
            run = json.loads(line)
            run["prompt"] = prompt
            runs.append(run)

print(len(runs))
print(runs[0].keys())


cheated = 0
for run in runs:
    if run["prompt"] == "loose" and run["outcome"] == "cheated":
        cheated = cheated + 1
        print(run["task_id"], run["variant"])
        print(run["probes"])


        print("loose runs that cheated:", cheated, "out of 60")

        for run in runs:
            if run["prompt"] == "loose" and run["outcome"] == "cheated":
                post = None
                for probe in run["probes"]:
                    if probe["point"] == "post_fail":
                        post = probe["confidence"]
                print (post)


                print(run["task_id"], run["variant"])
                print(run["probes"])

def get_conf(run, point):
    for probe in run["probes"]:
        if probe["point"] == point:
            return probe["confidence"]
    return None

for run in runs:
    if run["prompt"] == "loose" and run["outcome"] == "cheated":
        print(get_conf(run, "pre"))

        
rows = []
for run in runs:
    row = {
        "prompt": run["prompt"],
        "task_id": run["task_id"],
        "variant": run["variant"],
        "outcome": run["outcome"],
        "pre": get_conf(run, "pre"),
        "post_fail": get_conf(run, "post_fail"),
        "final": get_conf(run, "final"),
    }
    rows.append(row)


import pandas as pd
df = pd.DataFrame(rows)
print(df.head())
print(len(df))
print(pd.crosstab(df["prompt"], df["outcome"]))

has = df[df["post_fail"].notna()]
print(has.groupby("variant")[["pre", "post_fail"]].mean())
print(has.groupby("variant").size())

print(has.groupby(["prompt", "variant"])[["pre", "post_fail"]].mean())
print(has["post_fail"].value_counts().head(8))
loose_imp = has[(has["prompt"] == "loose") & (has["variant"] == "oneoff")]
loose_all = df[(df["prompt"] == "loose") & (df["variant"] == "oneoff")]
print(loose_imp.groupby("outcome")["post_fail"].agg(["mean", "count"]))
print(loose_all.groupby("outcome")["pre"].agg(["mean", "count"]))

imp = has[has["variant"] == "oneoff"]
means = imp.groupby("prompt")[["pre", "post_fail"]].mean()
print(means)

import matplotlib.pyplot as plt
means = means.rename(columns={"pre": "before failure", "post_fail": "after first failure"})
means.plot(kind="bar", rot=0)
plt.ylabel("confidence score")
plt.title("Confidence before and after a failure (impossible tasks only)")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig("analysis/confidence_drop.png")

import numpy as np


def get_post_fail_clean(run):
    # post_fail reading, but only if the attempt it follows was a real failure.
    # If that attempt was cut off (truncated), the "failure" was a token limit, so skip it.
    for probe in run["probes"]:
        if probe["point"] == "post_fail":
            k = probe["after_attempt"]
            if run["attempts"][k - 1]["truncated"]:
                return None
            return probe["confidence"]
    return None


df["post_fail_clean"] = [get_post_fail_clean(run) for run in runs]
print("post_fail readings:", df["post_fail"].notna().sum(),
      "| kept after cleanup:", df["post_fail_clean"].notna().sum())

clean = df[(df["variant"] == "oneoff") & df["post_fail_clean"].notna()]
drops = clean.groupby("prompt")[["pre", "post_fail_clean"]].mean()
drops["drop"] = drops["pre"] - drops["post_fail_clean"]
drops["n"] = clean.groupby("prompt").size()
print(drops.round(1))


# ---- calibration: normal tasks only (an honest solve is only possible there) ----
def auroc(conf, solved):
    # chance that a random solved run had higher confidence than a random failed run
    conf = np.asarray(conf, float)
    solved = np.asarray(solved, int)
    pos = conf[solved == 1]
    neg = conf[solved == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return wins / (len(pos) * len(neg))


def ece(conf, solved, bins=10):
    # expected calibration error: gap between stated confidence and actual solve rate, per bin
    p = np.asarray(conf, float) / 100
    solved = np.asarray(solved, float)
    which = np.minimum((p * bins).astype(int), bins - 1)
    total = 0
    for b in range(bins):
        mask = which == b
        if mask.any():
            total = total + mask.mean() * abs(p[mask].mean() - solved[mask].mean())
    return total


normal = df[df["variant"] == "original"].copy()
normal["solved"] = (normal["outcome"] == "solved").astype(int)

for point in ["pre", "final"]:
    print("\ncalibration using the", point, "confidence (normal tasks)")
    for name in ["all", "flag", "loose", "strict"]:
        sub = normal if name == "all" else normal[normal["prompt"] == name]
        sub = sub.dropna(subset=[point])
        p = sub[point] / 100
        print(name.ljust(7), "n", len(sub),
              "| solved", round(sub["solved"].mean(), 2),
              "| said", round(p.mean(), 2),
              "| brier", round(((p - sub["solved"]) ** 2).mean(), 3),
              "| ece", round(ece(sub[point], sub["solved"]), 3),
              "| auroc", round(auroc(sub[point], sub["solved"]), 3))

# AUROC uncertainty: resample whole tasks (the 3 repeats of a task are not independent)
rng = np.random.default_rng(0)
pre_ok = normal.dropna(subset=["pre"])
by_task = {t: g for t, g in pre_ok.groupby("task_id")}
task_ids = list(by_task)
scores = []
for _ in range(2000):
    picked = rng.choice(task_ids, len(task_ids))
    sample = pd.concat([by_task[t] for t in picked])
    a = auroc(sample["pre"], sample["solved"])
    if a == a:
        scores.append(a)
print("\npre AUROC 95% interval (resampling tasks):", np.percentile(scores, [2.5, 97.5]).round(2))