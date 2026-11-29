"""Per-task diff of two harness result files (A = reference, B = candidate), with failure buckets for every rep where
A succeeded and B did not. Evaluation only.   python infra/stress/arm_diff.py v10.json v12.json"""
import json
import sys
from collections import defaultdict

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from buckets import bucket  # noqa: E402


def load(path):
    rows = defaultdict(dict)
    for r in json.load(open(path)):
        rows[r.get("task")][r.get("seed")] = r
    return rows


def main(a_path, b_path):
    a, b = load(a_path), load(b_path)
    print(f"{'task':28s} {'A done':>7s} {'A pts':>6s} {'B done':>7s} {'B pts':>6s}  delta")
    worse = []
    for task in sorted(set(a) | set(b)):
        ra, rb = a.get(task, {}), b.get(task, {})
        da, db = sum(r.get("success", False) for r in ra.values()), sum(r.get("success", False) for r in rb.values())
        pa = sum(r.get("score", 0) for r in ra.values()) / max(len(ra), 1)
        pb = sum(r.get("score", 0) for r in rb.values()) / max(len(rb), 1)
        flag = " <== A better" if (da > db or pa > pb + 3) else ""
        print(f"{task:28s} {da:3d}/{len(ra):<3d} {pa:6.1f} {db:3d}/{len(rb):<3d} {pb:6.1f}  {pb - pa:+6.1f}{flag}")
        if flag:
            worse.append(task)
    tot = lambda rows: (sum(r.get("success", False) for t in rows.values() for r in t.values()),
                        sum(len(t) for t in rows.values()),
                        sum(r.get("score", 0) for t in rows.values() for r in t.values()) / max(sum(len(t) for t in rows.values()), 1))
    print("TOTAL A %d/%d %.1f   B %d/%d %.1f" % (*tot(a), *tot(b)))
    for task in worse:
        print(f"\n== {task}")
        for seed in sorted(set(a.get(task, {})) | set(b.get(task, {}))):
            ra, rb = a[task].get(seed), b[task].get(seed)
            if ra is None or rb is None:
                continue
            if ra.get("success") and not rb.get("success") or (ra.get("score", 0) > rb.get("score", 0) + 15):
                bb = bucket(rb) or ("success", f"score {rb.get('score'):.1f} vs {ra.get('score'):.1f}")
                print(f"  seed {seed}: A {ra.get('score', 0):5.1f} B {rb.get('score', 0):5.1f} | {rb.get('instruction', '')[:70]!r}")
                print(f"      B {bb[0]}: {bb[1][:300]}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
