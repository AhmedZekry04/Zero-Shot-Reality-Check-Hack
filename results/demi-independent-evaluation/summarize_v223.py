"""Build a paired Markdown report from completed v22.3 experiment rows."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import NamedTemporaryFile


ARMS = ("A", "C", "D")
GROUPS = ("public", "synthetic")
PUBLIC = {"bolt_to_tray", "bolt_and_nut_to_fixture"}
SCREEN_ROWS = 3 * 8 * 8
HARDWARE_FIELDS = ("gpu", "gpu_name", "gpu_class", "precision", "inference_precision")


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def label(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def task_group(row):
    group = row.get("task_group")
    if group in GROUPS:
        return group
    return "public" if row["task"] in PUBLIC else "synthetic"


def failure_reason(row):
    return row.get("failure_code") or row.get("end_reason") or "unspecified"


def protective_stop(row):
    return (row.get("end_reason") == "protective_stop" or row.get("failure_code") == "protective_stop"
            or bool(row.get("protective_stop")))


@dataclass
class Phase:
    rows: dict
    errors: Counter
    duplicates: Counter

    @classmethod
    def read(cls, raw):
        rows = {arm: {} for arm in ARMS}
        errors, duplicates = Counter(), Counter()
        ambiguous = set()
        for row in raw:
            arm, task, seed = row.get("arm"), row.get("task"), row.get("seed")
            if arm not in rows:
                errors["unknown arm"] += 1
                continue
            if (row.get("error") or row.get("failure_code") == "infra_error" or not isinstance(task, str) or type(seed) is not int
                    or not number(row.get("score")) or type(row.get("success")) is not bool):
                errors[arm] += 1
                continue
            key = (task, seed)
            if (arm, key) in ambiguous:
                duplicates[arm] += 1
            elif key not in rows[arm]:
                rows[arm][key] = row
            elif rows[arm][key] != row:
                duplicates[arm] += 1
                ambiguous.add((arm, key))
                del rows[arm][key]
        return cls(rows, errors, duplicates)

    def paired(self, arm):
        baseline, candidate = self.rows["A"], self.rows[arm]
        pairs, incompatible = [], 0
        for key in sorted(baseline.keys() & candidate.keys()):
            a, b = baseline[key], candidate[key]
            mismatched = any(a.get(field) is not None and b.get(field) is not None
                             and a[field] != b[field] for field in HARDWARE_FIELDS)
            if mismatched or task_group(a) != task_group(b):
                incompatible += 1
            else:
                pairs.append((a, b))
        return pairs, incompatible


def score_bounds(pairs, samples=4000):
    """Resample entire seeds, retaining task correlations within each seed."""
    by_seed = defaultdict(list)
    for a, b in pairs:
        by_seed[a["seed"]].append(b["score"] - a["score"])
    if len(by_seed) < 2:
        return None
    clusters = [(sum(deltas), len(deltas)) for deltas in by_seed.values()]
    rng = Random(223)
    draws = []
    for _ in range(samples):
        trial = rng.choices(clusters, k=len(clusters))
        draws.append(sum(total for total, _ in trial) / sum(count for _, count in trial))
    draws.sort()
    lower = draws[int((samples - 1) * 0.025)]
    upper = draws[int((samples - 1) * 0.975)]
    return [lower, upper]


def score_interval(pairs):
    bounds = score_bounds(pairs)
    if bounds is None:
        return "—"
    lower, upper = bounds
    return f"[{lower:+.2f}, {upper:+.2f}]"


def mean_pair(pairs, field, digits=2):
    observations = [(a.get(field), b.get(field)) for a, b in pairs
                    if number(a.get(field)) and number(b.get(field))]
    if not observations:
        return "—"
    before, after = (mean(measurements) for measurements in zip(*observations))
    coverage = f" (n={len(observations)})" if len(observations) != len(pairs) else ""
    return f"{before:.{digits}f} → {after:.{digits}f} ({after - before:+.{digits}f}){coverage}"


def comparison_row(name, pairs):
    if not pairs:
        return f"| {label(name)} | 0 | — | — | — | — | — | — | — | — |"
    count = len(pairs)
    successful = [(a, b) for a, b in pairs if a["success"] and b["success"]]
    gained = sum(not a["success"] and b["success"] for a, b in pairs)
    lost = sum(a["success"] and not b["success"] for a, b in pairs)
    a_success, b_success = (len(successful) + lost, len(successful) + gained)
    rate = f"{a_success}/{count} → {b_success}/{count} ({(gained - lost) * 100 / count:+.1f} pp)"
    return (f"| {label(name)} | {count} | {mean_pair(pairs, 'score')} | {score_interval(pairs)} | "
            f"{rate} | {gained}/{lost} | {len(successful)} | {mean_pair(successful, 'score')} | "
            f"{mean_pair(successful, 'quality', 3)} | {mean_pair(successful, 'steps', 1)} |")


def counts(reasons):
    return ", ".join(f"{label(reason)} ×{count}" for reason, count in reasons.most_common()) or "none"


def comparison(phase, arm, include_aggregate=False):
    pairs, incompatible = phase.paired(arm)
    lines = [f"### {arm} versus A", "",
             "| Scope | Pairs | Mean points A → candidate (Δ) | 95% score Δ CI | Completion (Δ pp) | Gained/lost | Common successes | Common-success points | Quality | Steps |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    if include_aggregate:
        lines.append(comparison_row("Aggregate", pairs))
    for group in GROUPS:
        group_pairs = [(a, b) for a, b in pairs if task_group(a) == group]
        lines.append(comparison_row(group.title(), group_pairs))
        task_names = {row["task"] for side in ("A", arm) for row in phase.rows[side].values()
                      if task_group(row) == group}
        for task in sorted(task_names):
            lines.append(comparison_row(f"`{task}`", [(a, b) for a, b in group_pairs if a["task"] == task]))
    lines.append("")
    if incompatible:
        lines.extend([f"{incompatible} pairs had conflicting hardware, precision, or task-group metadata and were excluded.", ""])
    for group in GROUPS:
        subset = [(a, b) for a, b in pairs if task_group(a) == group]
        if not subset:
            continue
        a_reasons = Counter(failure_reason(a) for a, _ in subset if not a["success"])
        b_reasons = Counter(failure_reason(b) for _, b in subset if not b["success"])
        losses = [(b["score"] - a["score"], a, b) for a, b in subset if b["score"] < a["score"] - 1e-9]
        wins = sum(b["score"] > a["score"] + 1e-9 for a, b in subset)
        ties = len(subset) - len(losses) - wins
        lines.append(f"- **{group.title()}** {wins} score gains, {len(losses)} regressions, {ties} ties. "
                     f"Failure reasons in A were {counts(a_reasons)}. In {arm} they were {counts(b_reasons)}.")
        for delta, a, b in sorted(losses, key=lambda item: item[0])[:3]:
            lost = f" and lost completion ({label(failure_reason(b))})" if a["success"] and not b["success"] else ""
            lines.append(f"  - `{a['task']}`, seed {a['seed']}, changed by {delta:+.2f} points{lost}.")
    return lines + [""]


def safety_rows(phase):
    lines = ["| Arm | Scored | Protective stops | Episodes with clamps | Peak TCP force (N) | Peak momentum (kg m/s) | Peak power (W) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, arm_rows in phase.rows.items():
        rows = list(arm_rows.values())
        peaks = []
        for metric in ("tcp_force_n", "momentum_kg_m_s", "power_w"):
            values = [(row.get("safety_peaks") or {}).get(metric) for row in rows]
            values = [value for value in values if number(value)]
            peaks.append(f"{max(values):.2f}" if values else "—")
        stops = sum(map(protective_stop, rows))
        clamps = [row["clamps"] for row in rows if row.get("clamps") is not None]
        clamp_count = f"{sum(map(bool, clamps))}/{len(clamps)}" if clamps else "—"
        lines.append(f"| {arm} | {len(rows)} | {stops if rows else '—'} | {clamp_count} | {' | '.join(peaks)} |")
    return lines


def phase_lines(name, phase, comparison_arms, expected=None, include_aggregate=False):
    observed = sum(len(rows) for rows in phase.rows.values())
    availability = ", ".join(f"{arm} {len(phase.rows[arm])}" for arm in ARMS)
    coverage = f" of {expected}" if expected is not None else ""
    lines = [f"## {name}", "", f"Recorded {observed}{coverage} scored episodes ({availability}).", ""]
    if phase.errors:
        lines += [f"Rows with technical errors or incomplete metrics were excluded ({counts(phase.errors)}).", ""]
    if phase.duplicates:
        lines += [f"Conflicting duplicate episode keys were excluded ({counts(phase.duplicates)}).", ""]
    for arm in comparison_arms:
        lines.extend(comparison(phase, arm, include_aggregate))
    if observed:
        lines.extend(["### Safety observations", "", *safety_rows(phase), ""])
    return lines


def recommendation(selection, screen, confirmation):
    explicit = selection.get("recommendation")
    if explicit:
        return explicit
    picked = selection.get("candidate") or selection.get("selected_arm") or selection.get("arm")
    reason = selection.get("reason")
    count = sum(len(rows) for rows in screen.rows.values())
    if count < SCREEN_ROWS:
        if picked in ("C", "D") and selection.get("status") == "provisional_selected":
            return f"Arm {picked} leads the provisional matched screen. Screening and its reserved-seed check are awaiting full results."
        return "Treat the screening comparisons as provisional while the scheduled pairs finish."
    if picked not in ("C", "D"):
        return reason or "Retain the v22.3 defaults until a candidate demonstrates a reproducible gain."
    pairs, _ = confirmation.paired(picked)
    confirmed = selection.get("status") in ("complete", "confirmed", "validated")
    if not pairs or not confirmed:
        return f"Confirm arm {picked} against A on the reserved seeds before changing the default."
    public = [(a, b) for a, b in pairs if task_group(a) == "public"]
    synthetic = [(a, b) for a, b in pairs if task_group(a) == "synthetic"]
    if any(mean(b["score"] - a["score"] for a, b in group) < 0 for group in (public, synthetic) if group):
        return f"Retain A. Arm {picked} lost mean points in at least one confirmation group."
    if sum(b["success"] - a["success"] for a, b in pairs) < 0:
        return f"Retain A. Arm {picked} reduced completion across the confirmation pairs."
    if any(b["score"] > a["score"] for a, b in pairs) and mean(b["score"] - a["score"] for a, b in pairs) > 0:
        return f"Arm {picked} is supported by the confirmation paired means. Check the intervals for remaining uncertainty."
    return f"Retain A. The confirmation did not show a mean score benefit for arm {picked}."


def select_candidate(raw_screen):
    """Select a confirmation arm using only the complete, matched screen."""
    phase = Phase.read(raw_screen)
    task_names = {task for task, _ in phase.rows["A"]}
    expected = {(task, seed) for task in task_names for seed in range(9000, 9008)}
    if (len(task_names) != 8 or not PUBLIC.issubset(task_names)
            or any(set(phase.rows[arm]) != expected for arm in ARMS)):
        raise ValueError("selection requires all eight tasks at seeds 9000–9007 in every arm")
    if any(task_group(row) != ("public" if task in PUBLIC else "synthetic")
           for (task, _), row in phase.rows["A"].items()):
        raise ValueError("selection requires the two public tasks and six synthetic tasks")

    matched = {}
    for arm in ("C", "D"):
        pairs, incompatible = phase.paired(arm)
        if incompatible:
            raise ValueError(f"selection requires matched hardware, precision and task groups in {arm} versus A")
        matched[arm] = pairs
    return rank_pairs(matched)


def rank_pairs(matched, provisional=False):
    screen = {}
    for arm, pairs in matched.items():
        task_scores = defaultdict(list)
        for a, b in pairs:
            task_scores[a["task"]].append(b["score"] - a["score"])
        per_task = {name: mean(deltas) for name, deltas in task_scores.items()}
        delta = mean(per_task.values())
        stops_a = sum(protective_stop(a) for a, _ in pairs)
        stops_b = sum(protective_stop(b) for _, b in pairs)
        screen[arm] = {"matched_pairs": len(pairs), "mean_score_delta": delta, "per_task_score_delta": per_task,
                       "baseline_completions": sum(a["success"] for a, _ in pairs),
                       "candidate_completions": sum(b["success"] for _, b in pairs),
                       "baseline_protective_stops": stops_a, "candidate_protective_stops": stops_b,
                       "eligible": delta > 0 and stops_b <= stops_a}
    eligible = [arm for arm, stats in screen.items() if stats["eligible"]]
    chosen = max(eligible, key=lambda arm: (screen[arm]["mean_score_delta"], screen[arm]["candidate_completions"],
                                            arm == "C"), default=None)
    if chosen is None:
        reason = "Neither candidate improved mean points across the eight equally weighted tasks and passed the protective-stop criterion."
    else:
        delta = screen[chosen]["mean_score_delta"]
        reason = (f"Arm {chosen} ranked first among eligible candidates with a {delta:+.2f}-point paired mean "
                  "change across eight equally weighted tasks. Eligibility requires a gain and no added protective stops. "
                  "Ties favor more completions, then arm C.")
    status = "selected" if chosen else "no_benefit"
    if provisional:
        status = f"provisional_{status}"
    return {"candidate": chosen, "status": status, "reason": reason,
            "screen": screen, "confirmation_seeds": list(range(9100, 9116))}


def replace_text(path, content):
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def replace_json(path, payload):
    replace_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def distinct(values):
    return list({json.dumps(value, sort_keys=True): value for value in values}.values())


def runtime_lines(blocks):
    if not blocks:
        return []
    lines = ["## Observed Modal runtime", "",
             "| Phase | Worker groups | Worker seconds reported |",
             "|---|---:|---:|"]
    for phase in sorted({block.get("phase") or "unspecified" for block in blocks}):
        groups = [block for block in blocks if (block.get("phase") or "unspecified") == phase]
        durations = [block.get("wall_s") for block in groups if number(block.get("wall_s"))]
        duration = f"{sum(durations):.1f}" if durations else "—"
        lines.append(f"| {label(phase)} | {len(groups)} | {duration} |")
    verified = [block for block in blocks if block.get("runtime")]
    observed = {
        "engine_and_packages": distinct(
            {"engine": block.get("engine"), **{key: block["runtime"][key]
                for key in ("python", "packages", "renderer") if key in block["runtime"]}}
            for block in verified),
        "effective_arm_configuration": distinct(
            {"arm": block.get("arm"), **block["runtime"].get("effective_policy_config", {})}
            for block in verified),
        "observed_model_devices": distinct(
            {"arm": block.get("arm"), **state} for block in verified
            for state in block["runtime"].get("observed_model_devices", [])),
    }
    return lines + ["", "```json", json.dumps(observed, indent=2, ensure_ascii=False), "```", ""]


def render_report(data):
    metadata = data.get("metadata") or {}
    selection = data.get("selection") or {}
    screen = Phase.read(data.get("screen") or [])
    confirmation = Phase.read(data.get("confirmation") or [])
    lines = ["# Reality Check v22.3 independent evaluation", "",
             "## Recommendation", "", recommendation(selection, screen, confirmation), ""]
    if selection:
        lines.extend(["Selection record", "", "```json", json.dumps(selection, indent=2, ensure_ascii=False), "```", ""])
    lines.extend(["## Method", "",
                  "A uses v22.3 defaults, C adds `ZS_STAND_SLOW=1`, and D sets `ZS_PERC_HELD_SETTLE=6`. "
                  "The shared evaluation settings retain `ZS_CONTACT_SLOW=1` and segmented M16 straightening.", "",
                  "Part and safety outcomes come from paired episodes with the same task and seed. Mean points use "
                  "all scored pairs. The common-success columns use pairs completed by both arms. Quality is on "
                  "the evaluator’s 0–1 scale. Group means weight each observed pair equally, so a balanced "
                  "comparison gives each task equal weight. The 95% intervals are "
                  "percentiles from 4,000 paired bootstrap draws, resampling whole seeds within each scope. "
                  "Intervals from small samples are descriptive.", "",
                  "The initial bore pause adds `J45_SETTLE` when `J45_STEP > JOINT_STEP`. At the default fast wrist "
                  "setting, A and C hold for 7 steps initially and 3 after straightening. D holds for 10 and 6 steps. "
                  "Each executed M16 straightening segment also holds for `HELD_SETTLE`, which is 3 steps in A "
                  "and C or 6 steps in D.", ""])
    lines.extend(phase_lines("Screening · seeds 9000–9007", screen, ("C", "D"), SCREEN_ROWS))
    confirm_arms = [arm for arm in ("C", "D") if confirmation.rows[arm] or confirmation.errors[arm]]
    if confirm_arms or confirmation.rows["A"]:
        lines.extend(phase_lines("Reserved-seed confirmation", confirmation, confirm_arms, 256, include_aggregate=True))
    lines.extend(runtime_lines(data.get("runtime_blocks") or []))
    lines.extend(["## Provenance and settings", "", "```json", json.dumps(metadata, indent=2, ensure_ascii=False), "```", ""])
    return "\n".join(lines)


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=directory / "person_b_v223_results.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--record-selection", action="store_true", help="Record the confirmation arm from a complete screen")
    args = parser.parse_args()
    destination = args.output or args.results.with_name("person_b_v223_summary.md")
    payload = json.loads(args.results.read_text(encoding="utf-8-sig"))
    if args.record_selection:
        try:
            payload["selection"] = select_candidate(payload.get("screen") or [])
        except ValueError as exc:
            parser.error(str(exc))
        replace_json(args.results, payload)
    replace_text(destination, render_report(payload))


if __name__ == "__main__":
    main()
