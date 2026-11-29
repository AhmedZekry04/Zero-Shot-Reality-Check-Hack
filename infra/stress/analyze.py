"""Categorise stress-harness failures: python infra/stress/analyze.py run.json [run2.json ...] (evaluation only)."""
import json
import sys
from collections import Counter, defaultdict


def category(r):
    if r.get("success"):
        return "success"
    end, holds = r.get("end_reason"), set(r.get("holds", []))
    if end == "protective_stop":
        return "protective_stop"
    if end == "act_budget_exceeded":
        return "act_budget"
    if end == "policy_error":
        return "policy_error"
    if "no_reliable_plan" in holds:
        return "no_plan"
    zs = " ".join(r.get("zs", []))
    if "fixture side=None wrist=None" in zs:
        return "no_fixture"
    if any(h in holds for h in ("missing_target_or_support", "missing_after_tip_over", "missing_after_lay_down")):
        return "part_lost"
    if "waypoint_timeout" in holds or "lay_down_timeout" in holds or "tip_over_timeout" in holds:
        return "timeout"
    if any(h in holds for h in ("empty_grasp", "unreliable_grasp_orientation", "unreliable_retry_pose")):
        return "grasp"
    goals = r.get("goals", [])
    unmet = [g for g in goals if not g["met"]]
    if unmet and all(g["dxy_mm"] < 60 for g in unmet):
        return "placement"
    if unmet:
        return "not_moved_or_dropped"
    return "other"


def main(paths):
    for path in paths:
        rows = json.load(open(path))
        by_task = defaultdict(list)
        for r in rows:
            by_task[r.get("task")].append(r)
        total = Counter()
        print(f"== {path}")
        for task, rs in by_task.items():
            cats = Counter(category(r) for r in rs)
            total.update(cats)
            pts = sum(r.get("score", 0.0) for r in rs) / len(rs)
            print(f"  {task:30s} {cats['success']:2d}/{len(rs)} {pts:6.1f}  " + ", ".join(f"{k}={v}" for k, v in cats.most_common() if k != "success"))
        n = sum(total.values())
        pts = sum(r.get("score", 0.0) for r in rows) / max(len(rows), 1)
        print(f"  {'TOTAL':30s} {total['success']}/{n} {pts:6.1f}  " + ", ".join(f"{k}={v}" for k, v in total.most_common() if k != "success"))


if __name__ == "__main__":
    main(sys.argv[1:])
