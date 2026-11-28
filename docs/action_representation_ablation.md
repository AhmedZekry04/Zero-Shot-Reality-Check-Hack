# Action representation ablation

## Implementation audit

- **Engine:** a4979fcf6edbb147c6e76ac9f7c1f22112e00589. `TabletopEnv.step` increments the previous commanded target, limits the target, applies speed scaling, then tracks it through the servo. The default evaluation mode measures averaged force/momentum/power without tripping on those readings; box, J1/J3 and the 0.6 m/s flange limit remain enforced.
- **RL-ground-zero:** remote `ef1dabf` `tools/expert.py:clean_next_joints/step` previews the clean command on copied MuJoCo data when executed and clean commands differ. Its `tools/generate_demos.py:record` writes absolute next measured positions and the gripper command as LeRobot `action`, along with pre-action measured positions/velocities. The callback receives clean and executed commands but only uses them for episode-level DART RMS. It does not save exact commands per frame. `tools/train_augment.py:measured_delta` subtracts the pre-action measured joints and preserves the gripper label. The RL-ground-zero session's unpushed `2069ce5` trainer, as described in its handoff report, calls this conversion and mixes 15% real data; the remote does not contain that trainer, so its call site was not independently checked.
- **Shared BC at dev `27e1e6b`:** `tools/train_bc.py:chunk_targets` assumes the input `acts` is already a delta and normalizes arm labels by 0.05. `BCPolicy.predict` reverses that normalization and emits `joint_delta` without a measured-to-command inversion. `BCPolicy.act` then normally uses `MotionLimiter.guard_chunk`, which tracks a target estimate and limits tracking error and speed; its inspection does not establish compensation for the servo lag in measured-delta supervision.
- **Safe expert:** the collector calls the pinned `safe_branch_ik` and `MotionLimiter` from `305d632` (including the hard flange speed cap), on the shared tray expert and audit recorder. It does not change the production collector or either policy's normal guard settings.

## Paired action labels

Four supported public tray starts **50000–50003** (allocated range 50000–50999), once without noise and once with DART `0.03 × 0.05 rad`, all succeeded. This is four unique layouts and eight episodes, not eight independent starts. The collector binds each camera/proprioceptive frame to the action that follows it when rendering is enabled. It records both requested and safety-limited clean deltas; the exact executed command; target before and applied increment; clean scratch and actual next joint positions; gripper command; phase, outcome, seed, and step. Scratch and live next measured positions matched within `1e-14 rad` whenever the clean and executed commands matched: **743/743** no noise, **262/262** matching noisy rows (744 total). This directly checks the scratch servo against live physics on those steps; the counterfactual clean branch in noisy steps cannot simultaneously be observed live.

| No-noise clean measured minus safety-limited command | J1 | J2 | J3 | J4 | J5 | J6 |
|---|---:|---:|---:|---:|---:|---:|
| MAE (mrad) | 0.58 | 1.15 | 0.74 | 1.46 | 0.25 | 0.96 |
| RMSE (mrad) | 0.99 | 1.89 | 1.01 | 2.82 | 0.73 | 2.55 |
| Pearson r | .995 | .986 | .981 | .969 | .075 | .984 |
| Sum(abs(measured)) / sum(abs(command)) | 1.003 | .969 | 1.012 | .962 | 15.489 | .977 |
| Sign disagreements (%, including zero vs nonzero) | 27.9 | 16.2 | 20.7 | 17.0 | 41.3 | 27.7 |

J5 has little commanded motion; its large ratio does not mean it has large absolute error. Best correlation over tested lags −5…+5 steps occurred at +1 step (50 ms) for J3 and 0 for other joints; that does not imply a fixed inverse across runs. Integrating measured deltas instead of commanded deltas displaced the final hypothetical target by up to **20.41 mrad** on one joint (no noise), or **19.44 mrad** with noise. For these episodes the actual submitted and applied target increments showed less than 0.01 mrad per-joint MAE; the differences from measured labels reflect physical response, not material engine clipping. The outer motion limiter changed raw requested labels by up to 13.45 mrad per-joint mean. Use the post-limiter clean command for the commanded-label group, not the raw IK request.

| Phase (heuristic) | No-noise rows | No-noise MAE (mrad) | Noisy rows | Noisy MAE (mrad) |
|---|---:|---:|---:|---:|
| Approach | 335 | 0.747 | 336 | 0.784 |
| Descent | 0 | — | 0 | — |
| Grasp | 15 | 1.706 | 17 | 1.804 |
| Lift | 78 | 0.943 | 75 | 0.955 |
| Transport | 214 | 0.877 | 216 | 0.925 |
| Alignment | 24 | 1.268 | 24 | 1.284 |
| Placement | 77 | 0.900 | 76 | 0.896 |

![Per-joint and per-phase action mismatch on clean episodes](action_representation_errors.png)

## Open-loop oracle replay

Both no-noise, rendered episodes replayed through the pinned runtime HTTP `/act` and shared runner. Exact replay matched each recorded pre-action image and proprioceptive state, submitted command, target before and after application, measured post-state, physics hash, and score on every step. In both streams the episode finished successfully with `end_reason=null`, no protective stops, no runner clamps, and no holds.

| Seed | Commands | Official score | Steps | Grasp / pickup | Max lift (mm) | Max joint trajectory deviation (mrad) |
|---|---|---:|---:|---|---:|---:|
| 50000 | Exact | 102.28973 | 181 | Yes / yes | 183.47 | 0 |
| 50000 | Measured | 102.28973 | 181 | Yes / yes | 182.83 | 52.29 |
| 50001 | Exact | 101.81924 | 187 | Yes / yes | 186.47 | 0 |
| 50001 | Measured | 101.81924 | 187 | Yes / yes | 192.57 | 33.02 |

The two measured-command sequences altered the trajectory (worst-joint trajectory RMSE 20.64 and 14.83 mrad) without altering either score or outcome. That rules out a necessary failure from substituting measured deltas **on these two tray sequences**. It does not establish that the representations are interchangeable for learning, that safety-limited demonstrations cover learner errors, or that other tasks tolerate substitution. No weights were trained. The next discriminating experiment is the paired closed-loop BC comparison with an identical initial model, observations, split, gripper labels, and safety guard; omit real data in this experiment. Do not switch the shared pipeline on the basis of these two open-loop results.

## Reproduction

Use the a4979fc pack's `engine`, `runner` and `checks/rc_checks` on `PYTHONPATH`; use `MUJOCO_GL=egl RC_SAFETY_STOP=measure`. Fetch the safe expert revision before collecting. Keep large traces outside Git.

```sh
python -m tools.audit.action_representation collect --seeds 50000 50001 50002 50003 --out "$AUDIT/clean"
python -m tools.audit.action_representation collect --seeds 50000 50001 50002 50003 --noise 0.03 --out "$AUDIT/noisy"
python -m tools.audit.action_representation quantify "$AUDIT"/clean/*.npz --plot "$AUDIT/errors.png" > "$AUDIT/clean.json"
python -m tools.audit.action_representation collect --seeds 50000 50001 --render --out "$AUDIT/rendered"
python -m tools.audit.phase_eval --serve 18100 --tasks bolt_to_tray
# Run the replay client from the pinned policy runtime image:
python -m tools.audit.action_representation replay "$AUDIT/rendered/50000.npz" \
  --engine-url http://127.0.0.1:18100 --policy-port 18101 --out "$AUDIT/replay-50000"
```

The replay disables only the BC-side command-rewriting guard for both oracle streams: it is a test of what different commands do, not a model or adapter comparison. The HTTP adapter and all official runner/engine constraints still apply. The measured replay uses the recorded **actual** measured differences, not a counterfactual scratch output, with the identical gripper command and no extra recovery actions.

## Phases 4–5: paired tray pilot

The learner inputs are the same three current contract-decoded camera views, measured proprioception and instruction for both groups. The existing `bc` architecture does not consume goal images; no privileged state or real data enters either learner. Use rendered DART rollouts (noise parameter 0.03), successful supported-pose episodes only, and augment both groups identically with the shared trainer. A's arm label is the float32 clean scratch next measured configuration minus the float32 pre-action measured configuration, as in RL-ground-zero's conversion. B's arm label is the clean valid safety-limited command from that same state. Both use the same absolute gripper target and shared ±0.05-rad normalization; the raw measured labels are not re-clipped for training.

Predeclare the first 20 supported-pose seeds in `51000–51099` for every checkpoint: `51000–51007, 51009, 51011–51019, 51021, 51023`. Eligibility comes from the pack's initial pose before any rollout, not from model or expert score. Training samples come from a separate `50000–50999` allocation. The team's final seeds are not used. Shared `infra/eval.py` and `infra/suite.py` score the BC HTTP `/act` outputs with the standard guard, 1,200-step cap, public profile and default measure safety mode. Privileged simulator state is used by the evaluation probe only. A sustained divergence starts at the first of five consecutive post-action steps with any joint ≥50 mrad from the same-seed clean expert; step numbers are zero-based. Initial action MAE uses the actual first runner-submitted command, before state trajectories separate.

The a4979fc Modal CPU collection attempted seeds **50004–50075**: **63 successes**, **9 excluded poses**, no failed eligible episodes. We selected the first **56** successes in seed order (**24 bolt, 32 washer**, **10,265 rows**); the last selected seed is **50068**. Both groups use the same rendered observations and DART trajectories. The clean expert succeeded and picked up on **20/20** selected held-out resets, with mean score **101.994**, mean length **185.1** steps, median/max lift **186.8/193.8 mm**, and no protective stops. Expert phase counts (approach/descent/grasp/lift/transport/alignment/placement): **1609/0/77/399/1054/118/445**. In particular the phase heuristic misses expert descent in this task; a zero descent count is not evidence that the arm never moved down.

All four BC models trained on Modal **NVIDIA A10** (A10G allocation; L4 was queued with no capacity). Each used 2,000 AdamW updates, batch size 64, a 16-action prediction chunk and 4 executed actions. The split held out demonstration seeds **50044 and 50057**, leaving **9,910 training and 355 validation rows**. Byte hashes matched for the ordered images, proprioception, episode IDs, instructions and gripper labels across all four runs; initialization hashes matched within each pair and differed across training seeds. Neither representation had an arm label outside the ±0.05-rad bound (max absolute label **46.226 mrad A / 46.221 mrad B**). The table reports sampled training batch loss, not a mean over each interval.

| Group / training seed | Loss at 1k → 2k updates | Final val joint MAE (mrad/step) | Final val gripper accuracy | Checkpoint SHA-256 prefix |
|---|---:|---:|---:|---|
| A / 0 | 0.0711 → 0.0634 | 3.10 | 98.2% | `84acf918ff3b` |
| B / 0 | 0.0791 → 0.0699 | 3.36 | 98.1% | `a49e69c8cdb8` |
| A / 1 | 0.0666 → 0.0449 | 3.08 | 98.1% | `f253ca57770b` |
| B / 1 | 0.0730 → 0.0507 | 3.37 | 98.0% | `60b1bd0dc408` |

These validation errors are measured against each group's own target representation, so they do not establish which group tracks the intended expert better in closed loop. Full hashes, logs and checkpoints are in the private Modal artifact directory `tray-a4979-pilot-v1-cpu/models` (the suffix refers to collection, not training).

### Closed-loop results

All 80 held-out BC episodes completed without policy or infrastructure errors. Each row uses the same 20 scene seeds. For this single-goal task, “partial” counts unsuccessful episodes that ever registered a counted goal; a small nonzero score alone is not a partial success. A grasp requires both finger pads contacting the object with the gripper closed; pickup also requires a rise of at least 30 mm at that step. Lift reports peak object-height change whether or not it was held, so a high maximum in one episode is not evidence of reliable pickup.

| Group / training seed | Success / partial (of 20) | Mean official score | Grasp | Pickup | Placement given pickup | Lift median / max (mm) |
|---|---:|---:|---:|---:|---:|---:|
| A / 0 | 0 / 0 | 0.371 | 2/20 | 2/20 | 0/2 | 0.01 / 337.4 |
| B / 0 | 1 / 0 | 4.887 | 2/20 | 1/20 | 1/1 | 1.40 / 249.8 |
| A / 1 | 1 / 0 | 5.256 | 2/20 | 2/20 | 1/2 | 9.01 / 260.0 |
| B / 1 | 1 / 0 | 5.203 | 1/20 | 1/20 | 1/1 | 1.19 / 203.1 |

| Group / training seed | Protective stops (of 20) | Step limits (of 20) | Episodes with clips | Clip hits per 100 steps | Length mean (range) | /act p50 / p95 (ms) |
|---|---|---:|---:|---:|---|---:|
| A / 0 | 2 (1 right, 1 front) | 18 | 0/20 | 0 | 1113.6 (137–1200) | 16.9 / 22.1 |
| B / 0 | 5 (4 right, 1 front) | 14 | 0/20 | 0 | 943.6 (110–1200) | 17.0 / 23.2 |
| A / 1 | 4 (2 right, 1 front, 1 TCP speed) | 15 | 4/20 | 0.444 | 1037.0 (158–1200) | 17.7 / 22.8 |
| B / 1 | 1 (TCP speed) | 18 | 6/20 | 0.252 | 1111.9 (162–1200) | 16.2 / 23.2 |

Clips are runner-reported per-joint limit hits (not policy guard adjustments); all were wrist_3 absolute joint-range hits (**92** for A/1 and **56** for B/1). There was no engine TCP/elbow speed scaling; the hard TCP protective stop is a distinct check. Latency is the shared harness's end-to-end HTTP `/act` timing over calls, pooled across Modal A10 and A10G workers and excluding engine response time. It is not an isolated forward-pass benchmark.

| Group / training seed | Approach | Descent | Grasp | Lift | Transport | Alignment | Placement | First action MAE, median (mrad) | Sustained divergence min / median / max step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A / 0 | 22003 | 15 | 37 | 87 | 129 | 0 | 0 | 3.81 | 2 / 24 / 43 |
| B / 0 | 18102 | 71 | 538 | 31 | 59 | 64 | 7 | 5.01 | 2 / 18.5 / 43 |
| A / 1 | 20136 | 256 | 165 | 69 | 87 | 12 | 14 | 3.74 | 2 / 19 / 53 |
| B / 1 | 21707 | 247 | 197 | 31 | 39 | 5 | 11 | 4.87 | 2 / 17 / 51 |

Every policy departed from its clean same-seed expert during **approach** on every episode, and all **77 failed episodes** ended in the approach phase (the classifier can return to approach after losing a grasp). The very first submitted actions already differed, and the earliest sustained joint deviation began at **step 2** for all four policies, including on matched seed **51000**. Only **6/80** episodes picked up under the two-pad metric; **3/6** of those completed placement. The absence of runner clipping on two entire checkpoints, despite persistent early divergence and rare pickup, rules out runner clipping as a necessary explanation for the dominant failure.

**Interpretation:** B had **2/40** successes versus A's **1/40**, a single additional successful matched rollout; the mean score was **5.045 vs 2.814**. The differences did not consistently favor B across training seeds or earlier milestones: A picked up **4/40** and B **2/40**, and both stopped **6/40**. There is not enough evidence to choose a representation for the shared pipeline or to declare the representations equivalent. The next useful experiment would target approach-to-pickup feedback: compare experts and learners on matched early observations and verify safe expert recovery from the learner's actual off-trajectory states before any targeted correction collection or expansion.

Run these from the experiment worktree with Modal credentials configured, the pinned expert commit fetched, and `RC_BUNDLE` pointing to the extracted a4979fc pack. The dedicated private Modal volume is `zeroshot-action-representation`; no historical volume or checkpoint is used.

```sh
python -m modal run -m infra.modal_action_ablation::record --tag "$TAG" --output "$AUDIT/pilot-collection.json"
python -m modal run -m infra.modal_action_ablation::train --tag "$TAG" \
  --collection "$AUDIT/pilot-collection.json" --output "$AUDIT/pilot-training.json"
python -m modal run -m infra.modal_action_ablation::evaluate --tag "$TAG" \
  --collection "$AUDIT/pilot-collection.json" --output "$AUDIT/pilot-evaluation.jsonl"
python -m tools.audit.action_representation summarize-pilot \
  "$AUDIT/pilot-evaluation.jsonl" "$AUDIT/pilot-collection.json" > "$AUDIT/pilot-summary.json"
```
