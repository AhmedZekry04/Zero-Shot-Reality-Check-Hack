"""Update the report from screen and separate reserved-seed checkpoints."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys
from time import sleep

from summarize_v223 import (
    GROUPS, PUBLIC, SCREEN_ROWS, Phase, distinct, number, protective_stop, rank_pairs, render_report,
    replace_json, replace_text, score_bounds, select_candidate, task_group,
)


RESERVED_SEEDS = range(9100, 9116)


def load_checkpoint(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def combine(screen, confirmation):
    if confirmation is None:
        return screen
    if confirmation.get("metadata") != screen.get("metadata"):
        raise ValueError("Screen and confirmation checkpoints have different metadata")
    selection = screen.get("selection") or {}
    finalized = selection.get("status") in ("completed", "validated")
    return {**screen,
            "selection": selection if finalized else confirmation.get("selection") or selection,
            "confirmation": screen.get("confirmation", []) if finalized else confirmation.get("confirmation", []),
            "runtime_blocks": distinct([*(screen.get("runtime_blocks") or []), *(confirmation.get("runtime_blocks") or [])])}


def provisional_selection(screen):
    phase = Phase.read(screen.get("screen") or [])
    groups = (screen.get("metadata") or {}).get("task_groups")
    if groups:
        if set(groups.get("public", [])) != PUBLIC or len(set(groups.get("synthetic", []))) != 6:
            raise ValueError("Provisional selection requires the two public and six synthetic tasks")
        tasks = PUBLIC | set(groups["synthetic"])
    else:
        tasks = {task for task, _ in phase.rows["A"]}
    if len(tasks) != 8 or not PUBLIC.issubset(tasks):
        raise ValueError("Provisional selection requires rows for all eight tasks")

    indexed = {}
    for arm in ("C", "D"):
        pairs, _ = phase.paired(arm)
        indexed[arm] = {(a["task"], a["seed"]): (a, b) for a, b in pairs
                        if a["task"] in tasks and 9000 <= a["seed"] <= 9007}
    common = sorted(indexed["C"].keys() & indexed["D"].keys())
    by_task = defaultdict(list)
    for task, seed in common:
        by_task[task].append(seed)
    pending = [f"{task} ({len(by_task[task])}/4)" for task in sorted(tasks) if len(by_task[task]) < 4]
    if pending:
        raise ValueError("Need four common matched seeds per task. Awaiting " + ", ".join(pending))

    selection = rank_pairs({arm: [pairs[key] for key in common] for arm, pairs in indexed.items()}, provisional=True)
    selection["reason"] = (f"Provisional comparison over {len(common)} common task/seed pairs per candidate. "
                           + selection["reason"])
    selection["matched_seeds_by_task"] = dict(by_task)
    return selection


def create_provisional(screen_path, checkpoint):
    if checkpoint.resolve() == screen_path.resolve():
        raise ValueError("Use a separate confirmation checkpoint")
    if checkpoint.exists():
        raise ValueError(f"Confirmation checkpoint already exists at {checkpoint}")
    screen = load_checkpoint(screen_path)
    selection = provisional_selection(screen)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    replace_json(checkpoint, {"metadata": screen["metadata"], "screen": [], "selection": selection,
                              "confirmation": [], "runtime_blocks": []})
    print(json.dumps(selection, indent=2), flush=True)


def confirmation_statistics(pairs, candidate):
    grouped = defaultdict(list)
    for baseline, changed in pairs:
        grouped[baseline["task"]].append((baseline, changed))
    metrics = {"pairs": len(pairs), "seeds": len({a["seed"] for a, _ in pairs}),
               "paired_score_delta_ci95": score_bounds(pairs),
               "gained_successes": sum(not a["success"] and b["success"] for a, b in pairs),
               "lost_successes": sum(a["success"] and not b["success"] for a, b in pairs),
               "arms": {}}
    for index, arm in enumerate(("A", candidate)):
        task_means = {task: mean(pair[index]["score"] for pair in selected) for task, selected in grouped.items()}
        rows = [pair[index] for pair in pairs]
        peaks = {}
        for metric in ("tcp_force_n", "momentum_kg_m_s", "power_w"):
            values = [(row.get("safety_peaks") or {}).get(metric) for row in rows]
            peaks[metric] = max((value for value in values if number(value)), default=None)
        clamps = [row["clamps"] for row in rows if row.get("clamps") is not None]
        metrics["arms"][arm] = {"equal_task_score_mean": mean(task_means.values()),
                               "mean_scores_by_task": task_means,
                               "completions": sum(row["success"] for row in rows),
                               "protective_stops": sum(map(protective_stop, rows)),
                               "peak_safety": peaks, "clamp_reports": len(clamps),
                               "episodes_with_clamps": sum(map(bool, clamps))}
    a, b = metrics["arms"]["A"], metrics["arms"][candidate]
    metrics["equal_task_score_delta"] = b["equal_task_score_mean"] - a["equal_task_score_mean"]
    return metrics


def confirmation_decision(summary, candidate):
    overall = summary["aggregate"]
    a, b = overall["arms"]["A"], overall["arms"][candidate]
    delta = overall["equal_task_score_delta"]
    valid = (delta > 0 and b["completions"] >= a["completions"]
             and b["protective_stops"] <= a["protective_stops"])
    prefix = f"Use {candidate}." if valid else "Retain A."
    rationale = [f"{prefix} The held-out equal-task mean changed by {delta:+.2f} points for {candidate} across "
                 f"{overall['pairs']} matched pairs. Completions were {a['completions']} in A and {b['completions']} "
                 f"in {candidate}. Protective stops were {a['protective_stops']} in A and {b['protective_stops']} in {candidate}."]
    public = summary["public"]
    public_a, public_b = public["arms"]["A"], public["arms"][candidate]
    if public["equal_task_score_delta"] < 0:
        rationale.append(f"The public mean regressed by {abs(public['equal_task_score_delta']):.2f} points.")
    for task, before in public_a["mean_scores_by_task"].items():
        change = public_b["mean_scores_by_task"][task] - before
        if change < 0:
            rationale.append(f"Public task `{task}` changed by {change:+.2f} points.")
    if public_b["completions"] < public_a["completions"]:
        rationale.append(f"Public completions fell from {public_a['completions']} to {public_b['completions']}.")
    if public_b["protective_stops"] > public_a["protective_stops"]:
        rationale.append(f"Public protective stops rose from {public_a['protective_stops']} to {public_b['protective_stops']}.")
    for scope, stats in summary.items():
        bounds = stats["paired_score_delta_ci95"]
        if bounds and bounds[0] <= 0 <= bounds[1]:
            rationale.append(f"The {scope} 95% paired score interval includes zero ({bounds[0]:+.2f} to {bounds[1]:+.2f}).")
    return ("validated" if valid else "completed"), (candidate if valid else "A"), " ".join(rationale)


def finalize_data(screen, confirmation):
    data = combine(screen, confirmation)
    if len(screen.get("screen") or []) != SCREEN_ROWS:
        raise ValueError("Finalization requires 192 screen rows")
    complete_screen = select_candidate(screen["screen"])
    basis = confirmation.get("selection") or {}
    candidate = basis.get("candidate")
    if candidate not in ("C", "D") or basis.get("confirmation_seeds") != list(RESERVED_SEEDS):
        raise ValueError("Confirmation requires a recorded candidate and reserved seeds 9100–9115")
    tasks = {row["task"] for row in screen["screen"]}
    expected = {(task, seed) for task in tasks for seed in RESERVED_SEEDS}
    rows = confirmation.get("confirmation") or []
    phase = Phase.read(rows)
    if (len(rows) != 2 * len(expected) or set(phase.rows["A"]) != expected
            or set(phase.rows[candidate]) != expected):
        raise ValueError("Finalization requires 128 pairs across all eight tasks and seeds 9100–9115")
    pairs, incompatible = phase.paired(candidate)
    if incompatible or any(task_group(a) != ("public" if a["task"] in PUBLIC else "synthetic") for a, _ in pairs):
        raise ValueError("Confirmation has conflicting task groups, hardware, or precision")
    summary = {group: confirmation_statistics([(a, b) for a, b in pairs if task_group(a) == group], candidate)
               for group in GROUPS}
    summary["aggregate"] = confirmation_statistics(pairs, candidate)
    status, recommended, rationale = confirmation_decision(summary, candidate)
    data.update(confirmation=rows, selection={**basis, "basis_before_confirmation": basis,
                "status": status, "recommended_arm": recommended, "recommendation": rationale,
                "confirmation_summary": summary, "full_screen_candidate": complete_screen["candidate"]})
    return data


def finalize(screen_path, confirmation_path, output):
    if confirmation_path is None or screen_path.resolve() == confirmation_path.resolve():
        raise ValueError("Supply a separate confirmation checkpoint with --confirmation")
    data = finalize_data(load_checkpoint(screen_path), load_checkpoint(confirmation_path))
    report = render_report(data)
    replace_json(screen_path, data)
    replace_text(output, report)
    print(data["selection"]["recommendation"], flush=True)


def stamp(path):
    if path is None:
        return None
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_mtime_ns, info.st_size


def refresh(screen_path, confirmation_path, output, watch, interval):
    last = None
    while True:
        version = (stamp(screen_path), stamp(confirmation_path))
        if version != last:
            try:
                screen = load_checkpoint(screen_path)
                confirmation = load_checkpoint(confirmation_path) if version[1] is not None else None
                data = combine(screen, confirmation)
                replace_text(output, render_report(data))
            except (FileNotFoundError, PermissionError, json.JSONDecodeError):
                if not watch:
                    raise
            else:
                last = version
                print(f"Updated {output.name} from {len(data.get('screen') or [])} screen rows "
                      f"and {len(data.get('confirmation') or [])} confirmation rows.", flush=True)
        if not watch:
            return
        sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path, nargs="?",
                        default=Path(__file__).resolve().with_name("person_b_v223_results.json"))
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--interval", type=float, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--create-provisional", type=Path, metavar="CONFIRMATION_CHECKPOINT")
    mode.add_argument("--finalize", action="store_true", help="Merge complete confirmation into canonical results")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("Use a positive polling interval")
    try:
        if args.create_provisional:
            create_provisional(args.screen, args.create_provisional)
        else:
            output = args.output or args.screen.with_name("person_b_v223_summary.md")
            sources = [args.screen, args.confirmation] if args.confirmation else [args.screen]
            if output.resolve() in {path.resolve() for path in sources}:
                raise ValueError("Use a separate Markdown output")
            if args.finalize:
                finalize(args.screen, args.confirmation, output)
            else:
                refresh(args.screen, args.confirmation, output, args.watch, args.interval)
    except KeyboardInterrupt:
        sys.exit(0)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
