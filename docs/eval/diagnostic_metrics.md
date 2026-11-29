# Shared tabletop manipulation diagnostics (v1)

Use `tabletop-manipulation-v1` for cross-model comparisons on Reality Check
packs `a4979fc` and `60b22ac`. These metrics are **not competition points**.
Record them in the evaluator only, alongside the unchanged official score
and outcome. Do not add simulator state or diagnostics to policy inputs,
engine HTTP responses, policy logs, or submission files.

## Sampling

Identify each repetition by the engine reset's episode ID (not the seed:
warmup can reuse it). After reset, take the world-frame body-origin Z for
each distinct part named in the active task variant's goals. Exclude decoys,
clutter, and stationary fixtures/bases unless they are themselves goal parts.
Sample after each **applied 20 Hz control step**, including within a chunk and
on the terminal stop. Do not sample policy calls, warmup, or solver substeps.

| Metric | Per-target rule |
|---|---|
| Grasp | At least one sampled step when the **same part** contacts both collision pads (`gripper/left_pad1`, `gripper/right_pad1`). Use the engine's current MuJoCo contact pairs; wrist or single-pad contact does not count. This is a contact proxy, not a force-closure test. |
| Sustained pickup | Bilateral contact and a body-origin Z rise of **at least 0.020 m** from reset, jointly true for **5 consecutive control steps (0.25 s)**. Latch success at the fifth sample. |
| Maximum lift | Maximum sampled Z minus reset Z, floored at zero, in metres; includes unheld movement. It does not prove grasp or measure bottom clearance. |
| Transport retention | Fraction of steps with bilateral contact **after** first confirmed pickup and **before** the first release at a valid goal pose (official `pose_ok && released`, no rest requirement). Exclude the release sample; if there is no such release, count through the final sample. Count brief contact losses in the denominator; report null when there are no transport samples. No re-start of this window on regrasp. |
| Drop proxy | **3 consecutive transport samples (0.15 s)** without bilateral contact before valid release. This can include a deliberate release away from goal; it is not proof of a physical fall. |
| Placement | All goals for that part have official `GoalState.met` on the final sampled step: valid pose, released from robot contact, at rest, and not in a wrong seat. Do not use a doneness cutoff. Placement does not include task-level ordering, decoy checks, or the full-task hold. |

Per-repetition `pickup_success` and `placement_success` require **all**
target parts. Keep the per-target fields so partial success on multi-object
tasks remains visible. Full-task completion is exactly the official
`success` flag. Preserve the original protective-stop record (limit, value,
step) when present.

Failure stage is `protective_stop:<limit>` first, then a non-timeout
protocol failure (`protocol_error`); official success has a null stage.
Explicit time-budget failures are `timeout`. For other unsuccessful
repetitions with samples, inspect only targets not finally placed and use the
earliest observed failure category: `no_grasp`, `no_pickup`, `dropped`, or
`misplaced`, in that order. Use `timeout` if all targets were finally
placed but the task did not complete. These are observational categories,
not causal claims. With no trace or no applied steps, target metrics are
null. Do not convert missing historic diagnostics into zeroes.

## Reporting and reuse

SmolVLA's existing Modal eval/rescore output adds a `diagnostics` field to
each official repetition row. For other models, use the same sampling and
thresholds, key diagnostics by engine episode ID, and join outcomes from
the existing runner. The reference is `smolvla/eval_diagnostics.py` in the
SmolVLA branch. Its observer writes only to a descriptor inherited by the
engine, not by the policy. The original HTTP payloads and score code are
unchanged.

Share pack, task/seed list, definition version, and number of measurable
repetitions with every comparison. Use measured repetitions as the
denominator for pickup and placement rates; report full completion and
protective stops over all official repetitions. Keep official scoring
separate and use the same held-out suite across models.
