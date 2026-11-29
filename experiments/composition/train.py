"""Fit a low-capacity changed-part classifier without looking at gate tasks, seeds or labels."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
from safetensors.numpy import save_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

from experiments.composition.suite import DISCOVERY


def load_rows(demos, survey):
    rows = [(r["variant"], r["seed"], r["x"], r["y"]) for r in map(json.loads, demos) if r["stage"] == "source"]
    for r in map(json.loads, survey):
        assert r["task"] in DISCOVERY and r["arm"] == "diagnostic"
        moved = {s[0] for s in r["expected"]}
        if r["parses"]:
            rows += [(r["task"], r["seed"], x, int(k in moved)) for k, x in r["parses"][-1]["source"].items() if x]
    return rows


def train(rows, output):
    variants = sorted({v for v, *_ in rows if v not in DISCOVERY})
    holdout = set(random.Random(124).sample(variants, 5)) | {"d_tray_then_insert"}
    train, val = [[r for r in rows if (r[0] in holdout) == held] for held in [False, True]]
    def xy(rs):
        return np.array([r[2] for r in rs]), np.array([r[3] for r in rs])
    x, y = xy(train)
    model = LogisticRegression(C=1, class_weight="balanced", max_iter=200, random_state=124).fit(x, y)
    vx, vy = xy(val)
    prob = model.predict_proba(vx)[:, 1]
    low, high = .15, .85  # fixed in advance: abstain outside confident opposite decisions
    report = dict(train_scenes=len({r[:2] for r in train}), val_scenes=len({r[:2] for r in val}),
                  train=len(train), val=len(val), holdout=sorted(holdout),
                  balanced_accuracy=balanced_accuracy_score(vy, prob >= .5), auc=roc_auc_score(vy, prob),
                  confusion=confusion_matrix(vy, prob >= .5).tolist(), thresholds=[low, high],
                  false_confident_change=int(np.sum((prob >= high) & (vy == 0))),
                  false_confident_stay=int(np.sum((prob <= low) & (vy == 1))))
    save_file({k: np.array(v, dtype=np.float32) for k, v in
               dict(weight=model.coef_[0], bias=model.intercept_, thresholds=[low, high]).items()}, str(output))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["demos", "survey", "output"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.demos.open() as ds, args.survey.open() as ss:
        print(json.dumps(train(load_rows(ds, ss), args.output), indent=2))
