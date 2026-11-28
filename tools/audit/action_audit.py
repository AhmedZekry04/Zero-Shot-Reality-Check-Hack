"""Audit the pinned official LeRobot Parquets; never write to the source tree."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


REPO = "w3joe/reality-check-dataset"
REVISION = "39a058fa0a71ab0ae60dbdc14a83bab9e4964551"
CLAMP = 0.05
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


def require(condition, description):
    if not condition:
        raise ValueError(description)


def read_table(root, pattern):
    files = sorted(root.glob(pattern))
    require(files, f"No files match {root / pattern}")
    return pa.concat_tables([pq.ParquetFile(p).read() for p in files])


def md_table(headers, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in (headers, ["---"] * len(headers), *rows)
    )


def save_figures(out, subsets, proxy, same_episode, command, state, episode, frame, worst):
    fig, axes = plt.subplots(len(subsets), 1, figsize=(10, 10), sharex=True)
    for ax, (name, mask) in zip(axes, subsets):
        sample = abs(proxy[mask & same_episode]) * 1000
        ax.boxplot(sample, tick_labels=JOINTS, whis=(1, 99), showfliers=False)
        ax.axhline(CLAMP * 1000, linestyle="--", color="firebrick", label="50 mrad limit")
        ax.set_ylabel("mrad")
        ax.set_title(f"{name} — {len(sample):,} within-episode transitions", loc="left", fontsize=10)
        ax.set_ylim(0, 85)
    axes[0].legend(loc="upper left")
    fig.suptitle("Absolute measured displacements (boxes: IQR; whiskers: p1–p99)")
    fig.tight_layout()
    fig.savefig(out / "displacement_by_joint_task.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    bins = np.linspace(0, 1, 51)
    for ax, (name, mask) in zip(axes.flat, subsets):
        for arr, label in [(command, "command at t"), (state, "measured opening at t")]:
            ax.hist(arr[mask], bins=bins, weights=np.ones(mask.sum()) / mask.sum(),
                    histtype="step", linewidth=1.7, label=label)
        ax.set_title(name)
        ax.set_ylabel("Fraction of rows / bin")
        ax.set_xlabel("Normalized opening (0 = closed)")
    axes.flat[0].legend()
    fig.suptitle("Gripper command and measured opening are different signals")
    fig.tight_layout()
    fig.savefig(out / "gripper_distributions.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    m = episode == episode[worst]
    for joint, y in zip(JOINTS, proxy[m].T):
        ax.plot(frame[m], y * 1000, label=joint, linewidth=1)
    for limit in (-CLAMP, CLAMP):
        ax.axhline(limit * 1000, linestyle="--", color="firebrick")
    ax.scatter(frame[worst], proxy[worst, np.argmax(abs(proxy[worst]))] * 1000, color="black", zorder=3)
    ax.set(xlabel="Frame index", ylabel="Signed displacement (mrad)",
           title=f"Episode {episode[worst]}: largest displacement is at frame {frame[worst]}")
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(out / "worst_episode.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch only pinned Parquets, metadata and provenance")
    args = parser.parse_args()
    require(not args.out.resolve().is_relative_to(args.dataset.resolve()), "Output must be outside the source tree")
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=args.dataset, allow_patterns=[
            "data/*/*.parquet", "meta/episodes/*/*.parquet", "meta/info.json", "meta/stats.json",
            "meta/task_ids.json", "meta/tasks.parquet", "conversion_provenance.json",
        ])
    root, out = args.dataset, args.out
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((root / "meta/info.json").read_text())
    task_ids = {int(k): v for k, v in json.loads((root / "meta/task_ids.json").read_text()).items()}
    task_prompts = {r["task_index"]: r["task"] for r in pq.ParquetFile(root / "meta/tasks.parquet").read().to_pylist()}
    source = {r["episode_index"]: r for r in json.loads((root / "conversion_provenance.json").read_text())}
    metadata = read_table(root, "meta/episodes/*/*.parquet").to_pylist()
    table = read_table(root, "data/*/*.parquet").sort_by([("index", "ascending")])
    col = {}
    for name in table.column_names:
        require(table[name].null_count == 0, f"Null column entry: {name}")
        col[name] = np.asarray(table[name].to_pylist())
        require(np.isfinite(col[name]).all(), f"Non-finite entry: {name}")
    q, a, vel = (col[k] for k in ("observation.state", "action", "observation.velocity"))
    e, f, t, done, ix, task_index = (col[k].reshape(-1) for k in
                                    ("episode_index", "frame_index", "timestamp", "next.done", "index", "task_index"))
    require(q.shape == a.shape == (len(ix), 7) and vel.shape == (len(ix), 6), "Unexpected vector dimensions")
    for key in ("observation.state", "action", "observation.velocity"):
        require(info["features"][key]["names"][:6] == [j + "_joint" for j in JOINTS], f"Wrong joint order: {key}")
    require(info["fps"] == 20, "Unexpected output frame rate")
    require(len(ix) == info["total_frames"] and np.array_equal(ix, np.arange(len(ix))), "Invalid global indices")
    require(len(metadata) == len(source) == info["total_episodes"] == len(np.unique(e)), "Episode count mismatch")
    step_seconds = 1.0 / info["fps"]
    biggest_gap_error = 0.0
    gap_min, gap_max = float("inf"), 0.0
    episode_rows = []
    exact_by_shift = {offset: [0, 0] for offset in (-1, 0, 1, 2)}

    # The all-row proxy uses the publisher's source-derived terminal next position, not the next episode.
    # The verified proxy is independently computed from adjacent recorded observations, within episodes.
    proxy = a[:, :6] - q[:, :6]
    same_episode = np.zeros(len(ix), dtype=bool)
    within_proxy = np.full_like(proxy, np.nan)
    exceed = np.any(abs(proxy) > CLAMP, axis=1)
    for row in metadata:
        ep, lo, hi = (row[k] for k in ("episode_index", "dataset_from_index", "dataset_to_index"))
        pos = np.flatnonzero(e == ep)
        require(np.array_equal(pos, np.arange(lo, hi)), f"Invalid boundaries for episode {ep}")
        require(hi - lo == row["length"] == source[ep]["frames"] and hi > lo, f"Wrong length for episode {ep}")
        require(np.array_equal(f[pos], np.arange(len(pos))) and np.flatnonzero(done[pos]).tolist() == [len(pos) - 1],
                f"Invalid frame or terminal index in episode {ep}")
        tasks = np.unique(task_index[pos])
        require(len(tasks) == 1 and task_ids[tasks[0]] == source[ep]["task_id"] and row["tasks"] == [task_prompts[tasks[0]]],
                f"Task mismatch in episode {ep}")
        gaps = np.diff(t[pos])
        require(t[lo] == 0 and np.allclose(t[pos], f[pos] * step_seconds, atol=2e-6, rtol=0),
                f"Off-grid timestamp in episode {ep}")
        if gaps.size:
            gap_min, gap_max = min(gap_min, gaps.min()), max(gap_max, gaps.max())
            biggest_gap_error = max(biggest_gap_error, float(abs(gaps - step_seconds).max()))
        for offset, counts in exact_by_shift.items():
            start, end = lo + max(0, -offset), hi - max(0, offset)
            counts[0] += int(np.all(a[start:end, :6] == q[start + offset:end + offset, :6], axis=1).sum())
            counts[1] += max(0, end - start)
        verified = slice(lo, hi - 1)
        same_episode[verified] = True
        within_proxy[verified] = q[lo + 1:hi, :6] - q[verified, :6]
        exact = np.all(a[verified, :6] == q[lo + 1:hi, :6], axis=1)
        episode_rows.append([ep, task_ids[tasks[0]], source[ep]["source_kind"], source[ep]["source_path"],
                             len(pos), int(exact.sum()), int((~exact).sum()), int(exceed[verified].sum()),
                             int(exceed[hi - 1]), float(abs(proxy[pos]).max())])
    require(np.array_equal(same_episode, ~done), "Terminal mask mismatch")
    require(np.array_equal(proxy[same_episode], within_proxy[same_episode]), "Arm action does not equal next measured q")
    require(((0 <= q[:, 6]) & (q[:, 6] <= 1) & (0 <= a[:, 6]) & (a[:, 6] <= 1)).all(), "Gripper outside [0,1]")

    subsets = [("All", np.ones(len(ix), dtype=bool))] + [(name, task_index == i) for i, name in task_ids.items()]
    max_axis = abs(proxy).max(axis=1)
    worst = int(np.argmax(max_axis))
    per_task, per_joint, gripper = [], [], []
    for name, mask in subsets:
        verified = mask & same_episode
        d = within_proxy[verified]
        n_over = int((exceed & verified).sum())
        per_task.append([name, np.unique(e[mask]).size, int(mask.sum()), len(d), n_over,
                         f"{100 * n_over / len(d):.3f}%", int((mask & done & exceed).sum()),
                         int((mask & exceed).sum()), np.unique(e[mask & exceed]).size])
        for j, joint in enumerate(JOINTS):
            v = d[:, j]
            per_joint.append([name, joint, *[f"{x * 1000:.3f}" for x in (
                v.min(), v.max(), v.mean(), np.median(abs(v)), np.percentile(abs(v), 95),
                np.percentile(abs(v), 99))], int((abs(v) > CLAMP).sum())])
        cmd, state = a[mask, 6], q[mask, 6]
        closed, opened = cmd == 0, np.isclose(cmd, .8, rtol=0, atol=1e-6)
        gripper.append([name, int(closed.sum()), int(opened.sum()), int((~(closed | opened)).sum()),
                        *(f"{v:.4f}" for v in np.percentile(state, [0, 5, 50, 95, 100])),
                        f"{np.mean(abs(cmd - state)):.4f}"])

    report = ["# Generated action audit tables", "",
              f"**PASS:** {len(ix):,} finite rows, {len(metadata)} episodes, {same_episode.sum():,} exact next-position matches; "
              f"{exceed.sum()} source-derived proxy overshoots in {len(np.unique(e[exceed]))} episodes.", "",
              f"Within-episode output gap min/max: {gap_min:.9f}/{gap_max:.9f} s; max deviation from 0.05 s "
              f"{biggest_gap_error:.3g} s. Terminal rows: {int(done.sum())}.", "",
              "## Row alignment by offset", "",
              md_table(["k in action[t] == state[t+k]", "Exact (all six)", "Valid pairs"],
                       [[k, *v] for k, v in exact_by_shift.items()]), "",
              "## Per-task clamp counts", "",
              md_table(["Task", "Episodes", "Rows", "Verified pairs", "Verified >50 mrad", "Verified rate",
                        "Terminal >50 mrad", "All-row proxy >50 mrad", "Episodes with overshoot"], per_task), "",
              "## Per-joint verified displacements (mrad)", "",
              md_table(["Task", "Joint", "Min", "Max", "Signed mean", "p50 abs", "p95 abs", "p99 abs", "Abs >50"], per_joint), "",
              "## Gripper — all rows", "",
              md_table(["Task", "Cmd 0", "Cmd 0.8", "Cmd other", "State min", "State p05", "State p50",
                        "State p95", "State max", "Mean abs(cmd−state)"], gripper), "",
              "## Terminal and threshold detail", "",
              f"- Terminal max |proxy|: {max_axis[done].max():.9f} rad.",
              f"- Biggest proxy: {max_axis[worst]:.9f} rad, episode {e[worst]}, frame {f[worst]}, task {task_ids[task_index[worst]]}.",
              f"- Max-axis |proxy| p50/p95/p99 (rad): {np.percentile(max_axis, [50, 95, 99]).round(9).tolist()}.",
              f"- Counts at >0.055 / >0.075 / >0.10 rad: {[int((max_axis > x).sum()) for x in (.055, .075, .1)]}.",
              f"- Within 1e-6 rad of 0.05: {int((abs(max_axis - CLAMP) <= 1e-6).sum())} rows.",
              f"- Joint ordering verified against meta/info.json: {', '.join(JOINTS)}."]
    (out / "audit_tables.md").write_text("\n".join(report) + "\n")
    with (out / "episode_checks.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["episode_index", "task", "source_kind", "source_path", "rows", "exact_adjacent",
                         "mismatched_adjacent", "nonterminal_overshoot", "terminal_overshoot", "max_abs_proxy_rad"])
        writer.writerows(sorted(episode_rows))
    with (out / "overshoots.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["episode_index", "frame_index", "global_index", "task", "terminal", "timestamp_s",
                         "max_abs_rad", *JOINTS])
        for i in np.flatnonzero(exceed):
            writer.writerow([e[i], f[i], ix[i], task_ids[task_index[i]], done[i], t[i], max_axis[i], *proxy[i]])
    save_figures(out, subsets, proxy, same_episode, a[:, 6], q[:, 6], e, f, worst)
    print(report[2])


if __name__ == "__main__":
    main()
