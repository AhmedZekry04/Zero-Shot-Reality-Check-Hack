# Reality Check action-label audit

**Result:** The LeRobot arm action is exactly the **next measured absolute position**, not the simulator's target-relative command. We reproduced **310 steps in 39 episodes** above the simulator's ±0.05 rad per-axis limit when treating those positions as a measured-displacement proxy. A retained real rollout contains published ROS arm and gripper command topics; reconstructing *competition-format* actions from those messages is not yet verified.

## Phase 1: contract and public tasks

The public tasks are **`bolt_to_tray`** (M30×100 bolt on even seeds, M33 washer on odd seeds) and **`bolt_and_nut_to_fixture`** (small M16×50 bolt into its hole and M30 nut into its pocket, either order; M24×70 is a decoy). The source is the contestant README/rules and the two public task definitions, not the real dataset labels. The dataset's individual bolt and nut takes do not replicate the second task's joint scene or decoy requirement.

The runner clips an action before sending it to the engine. `TabletopEnv.step` adds accepted increments to the **previous commanded target**, clips absolute joint ranges, scales the target change if TCP or elbow would exceed **1.5 m/s**, then drives a servo with a **0.1 s** lookahead. One step is **50 ms**; normalized gripper is absolute. See [ACTION_SEMANTICS.md](ACTION_SEMANTICS.md) for the exact code trace, clamp order, gripper and safety limits, the stale API example HOME_Q, and the distinction between clean expert labels and noisy executed actions.

## Phase 2: independent Parquet verification

Used both frame Parquets and all episode/task metadata for the official `v3.0` commit `39a058fa0a71ab0ae60dbdc14a83bab9e4964551`. No pixel decoding or model training is needed for this check. Read rows in global index order and processed each stored episode slice independently; verified provenance, task text, ordering/dimensions, six joint names, zero-based frame and global indices, finite values, per-episode clocks and boundary flags. Each episode has exactly one terminal flag on its final row. The max timestamp gap deviation from nominal 50 ms is **1.14 µs** at float32 precision; this is the converted grid, not proof of raw sensor synchronization.

Within episodes, all **22,320/22,320** available next observations exactly match the six arm action numbers. Competing exact offsets **−1**, **0** and **+2** match 0 rows at all six joints. The **90 terminal targets** have no independent next observation in Parquet; the publisher's converter uses the unretained final source observation. They are never compared to the first row of a new episode. The largest terminal action-minus-state magnitude is **0.02462 rad**. None exceed 0.05 rad, so the count from independently verified pairs equals the original audit's all-row proxy count; percentages differ only because the denominator drops terminal rows (**1.389%** vs **1.383%**). No maximum-axis displacement is within 1e−6 rad of the threshold.

| Dataset task | Verified within-episode pairs | Rows over ±0.05 rad | % of pairs | Episodes with exceedance |
|---|---:|---:|---:|---:|
| `bolt_to_tray` | 11,501 | 43 | 0.374% | 9 / 47 |
| `bolt_to_fixture` | 5,228 | 219 | 4.189% | 16 / 18 |
| `nut_to_fixture` | 5,591 | 48 | 0.859% | 14 / 25 |
| **Total** | **22,320** | **310** | **1.389%** | **39 / 90** |

| Joint | Min / max signed (mrad) | p95 / p99 absolute (mrad) | Axes over ±50 mrad |
|---|---:|---:|---:|
| Shoulder pan | −23.719 / 23.849 | 10.805 / 17.641 | 0 |
| Shoulder lift | −32.784 / 35.598 | 22.110 / 27.427 | 0 |
| Elbow | −20.786 / 22.180 | 9.230 / 15.041 | 0 |
| Wrist 1 | −81.178 / 58.283 | 27.949 / 42.926 | 96 |
| Wrist 2 | −62.372 / 51.497 | 16.960 / 34.657 | 10 |
| Wrist 3 | −68.992 / 74.074 | 37.115 / 49.886 | 208 |

There are 314 over-limit joint components across 310 rows because some rows exceed on multiple axes; all are wrist axes. Maximum magnitude is **0.08118 rad**, wrist 1 at episode 53 frame 147 (`bolt_to_fixture`), which has a short run of exceedances, not a one-row episode boundary. Raw J6 correction is already present where applicable; do not apply +2π again. Joins must use current indices **0–89** because cached index stats still refer to prior IDs **3–92**.

**Gripper:** 5,476 target rows are zero, 11,474 are ~0.8, and 5,460 (24.4%) are intermediate. Measured opening spans 0.0088–1.0 (median 0.7489), with mean absolute command–measurement difference 0.0924. The distributions differ by task and cannot justify replacing the command with measured opening or blindly applying a binary threshold. This check does not estimate causal delays. MCAP timestamps and cameras are matched by log-time resampling; there is no way to validate policy input image time or true command-issuance alignment from the converted trajectory alone.

See [generated per-task × per-joint and gripper tables](audit_tables.md), [every episode](episode_checks.csv), and [all overshooting rows](overshoots.csv). Reproduce with [`action_audit.py`](../../tools/audit/action_audit.py) using the commands in the [audit index](README.md).

![Measured displacement by task and joint, with the 50 mrad contract limit shown as a reference](displacement_by_joint_task.png)

![Measured opening and gripper command distributions](gripper_distributions.png)

![Six axes of the episode with the largest measured displacement](worst_episode.png)

## Phase 3: read-only feasibility

Decoded two actual bags; [full inventory](mcap_inventory.md) contains topic/types, sample counts, rates, median gaps and log/publish/header offsets checked against both YAMLs. Reproduce on those same local samples with [`inspect_mcap.py`](../../tools/audit/inspect_mcap.py) (also needs `mcap`, `mcap-ros2-support`, PyYAML). No reconstructed command labels were produced.

| Bag | Published arm command messages | Published gripper command messages | Interpretation |
|---|---|---|---|
| `075121Z`, retained episode 59, 81.63 MB | **309** `trajectory_msgs/msg/JointTrajectory` on `/joint_trajectory_controller/joint_trajectory`, median gap **50.001 ms** | **312** single-value `std_msgs/msg/Float64MultiArray` messages on `/gripper/finger_position_controller/commands`, median gap **50.000 ms** | Real command publications exist. All arm messages contain one absolute position/velocity point, with six named joints in contract order and **50 ms** `time_from_start`. |
| `080711Z`, rejected idle, 17.58 MB | **0** | **0** | Still has 1,495 joint states and 1,494 controller-state messages. Controller state is therefore not itself proof of issued commands. |

For the retained bag, `/joint_states` and the controller-state streams run at ~494 and ~496 Hz over their active spans; the latter contains distinct `reference`, `feedback`, `error` and `output` position arrays. Measured gripper state is ~100 Hz. The arm trajectory's header stamp is zero on all 309 messages (its point's `time_from_start` is not a wall clock), and gripper commands have no header. MCAP stores epoch-ns log and publish times; median log−publish is **0.109 ms** for trajectory and **0.066 ms** for gripper commands. Joint/controller states have nonzero header stamps; the camera log−header medians are **16.4/17.5/29.3 ms** for left/right/wrist, which should not be interpreted as calibrated end-to-end latency. The released grid uses bag log time, not ROS header time. This is evidence for an approximate command publication timeline, not a uniquely synchronized observation/action pairing.

Across the **31** selected bags, the *published curation inventory* indicates **191–401 arm** and **189–404 gripper** messages per bag (only the two named bags were independently decoded). For similar rollouts, reconstructing the ROS-level **published absolute target stream** is realistic. Recovering the policy's original **target-relative delta** still requires verified bridge/publisher semantics for mapping, limiting and resets (including any previous-cycle target before the crop), confirmation of controller acceptance/interpolation, and matching to the actual observation-selection and command-time conventions. Neither desired/reference, actuator output, nor finite differences of feedback prove what the policy sent. The 59 hand-guided JSON takes do not contain original arm commands; don't infer them from measured motion.

## What to use and what would change next

- **Use now, with provenance:** verified same-episode measured deltas only as `real_displacement_proxy`; keep the original gripper target separate from measured state. For command supervision prefer exact simulator-issued commands; existing expert clean labels can represent **intended** requests, not the noisy actions actually sent. Never pass an absolute measured joint position as a delta.
- **Still uncertain:** precise real-policy-action reconstruction and clock alignment, whether the team expert runs successfully on both tasks/variants, and any closed-loop transfer gain.
- **Proposed files only:** create `action_adapter.py` and targeted unit tests; update team `tools/expert.py` to log clean/submitted commands, post-step state, IDs/time/outcome separately; update `tools/train_bc.py` to validate and preserve explicit provenance/mode and compare like-for-like splits. No change to the published contract or dataset is needed. Change `policy/bc.py` only if evaluation supports a different gripper output strategy.

No dataset, contestant, policy, or training code was changed. No simulator rollouts, adapter implementation, or training were started.
