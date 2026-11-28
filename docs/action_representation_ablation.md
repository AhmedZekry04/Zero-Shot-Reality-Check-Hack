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
