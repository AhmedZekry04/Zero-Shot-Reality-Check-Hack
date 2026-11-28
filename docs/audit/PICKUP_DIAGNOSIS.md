# Pickup diagnosis

## Engine and recorder

The supplied archive was extracted separately; its `PUBLISHED_FROM` identifies **a4979fcf6edbb147c6e76ac9f7c1f22112e00589**. Archive SHA-256: `fea65b4d6e53270716540c18d2a466ff359385323f49324324167485d2f8393d`. Source-built engine content identity: `sha256:099424b5ca365e5f197f37301ebe0935b0f8a232a02c7ec01eb13351a9b43d17`. The runtime policy image still carries the v13 release ID; it is not the engine source ID.

Compared with **8eda78fe605407ff01de3f8d2ab461b2601a3c72**:

| Area | Finding |
|---|---|
| Safety | `arm_limits.py:SafetyBox.check` and `tasks/tabletop.py:TabletopEnv._drive/_check_box` add always-on base-frame planes (x −0.50…0.95 m; y −0.60…0.45 m; z ≥ −0.20 m), J1 HOME ±90°, J3 −160…−30°, and instantaneous flange speed ≤0.6 m/s. A violation finishes the current 50 ms control step then stops, rather than scaling to 0.6. The old 150 N force, 25 kg·m/s momentum and 300 W power measurement and opt-in stop thresholds remain. |
| Arm action | `TabletopEnv.step` still clips per-step delta, accumulates against the previous commanded target, clips the absolute target, and applies TCP/elbow speed scaling before actuator tracking. Target deltas are not measured displacements. |
| Gripper and views | `TabletopEnv.step/_obs` retain the normalized absolute gripper target convention, separate from measured opening. `embodiment.py:robot_spec` clocks the gripper, bracket and wrist camera by 7π/8 about the tool axis; `tabletop.py` also narrows the spawn region and captures the goal image at HOME. Grasp, observation and safety equivalence to old rollouts cannot be assumed. |

`Expert.step` captures image/proprioception before dispatch and computes a clean label before adding noise. The runs below used the earlier `MotionLimiter` path, where clean limiting uses `commit=False` and only the submitted action updates the slew history. The current shared expert in `policy/skills.py` uses the engine's safety preview when available; the audit captures the resulting clean and submitted commands without changing that decision or the [Recorder v2](../recorder_v2.md) format and retention. `Expert.advance` refreshes the target from the simulator. The audit saves pre/post state, pre-target, applied increment, displacement, hash, and score per action. The engine stop row is appended after state update in the `finally` block. The standalone diagnostic recorder keeps stopped episodes; the legacy `tools.expert` CLI defaults to success only, and its `--keep all` includes only success or an episode with at least one counted goal. Stops with no counted goals are absent from legacy CLI shards.

The diagnostic noise was 0.03 × 0.05 = **1.5 mrad** Gaussian std. dev. on noisy steps. The environment used `RC_SAFETY_STOP=enforce`.

| Task | Seeds | Outcome |
|---|---|---|
| Tray/washer | 9000–9003 | **4/4 success**, 152–169 steps, score 103.28–104.81. |
| Fixture, supported starts | 9000, 9002 | **0/2 success**, both protective stops on `speed:tcp`, 238 and 240 steps. Turning on `--safe-motion` shifted both stops to `plane:left`, at 458 and 410 steps; both had one counted goal. |
| Fixture, excluded starts | 9001, 9003 | Skipped in expert recorder sample only. |

Across the six primary audit episodes, **607/1,120** steps had a clean-vs-submitted disagreement after casting to the same precision. The greatest per-joint difference between applied target increment and measured displacement was **27.05 mrad**. The validator passed the action-contract, target-chain, pre/post proprioception and terminal-row checks for these traces.

An original tray trace disagreed with the served BC input in **12,192/46,656 channel values (26.1%)** on the first image triplet, with max absolute difference 7. The recorder was using Pillow’s default JPEG chroma subsampling; the engine uses explicit 4:4:4. The standard recorder path now uses the engine’s JPEG options. This is not proof that the historical images have exactly the same discrepancy, and non-default render sizes still need separate acceptance.

**Oracle pass:** Tray 9000 (157 steps, score **104.34197941604253**) and 9001 (164 steps, score **103.71266685877796**) through the pinned v13 `rc_runtime` HTTP `/act`, normal BC preprocessing/formatting and the shared evaluator. Only the BC predictor was replaced. All submitted actions, pre-action image/proprio, post-action measured state, targets and applied deltas, engine hashes, step indices and scores matched exactly. No runner clamps or holds. Both replays succeeded. The recorder calls this `success_hold`; the runner encodes it as `success=true, end_reason=null`. Fixture replay remains unverified: the two supported fixture recordings stopped and are not successful oracle inputs.

## Reproduction

Set `PYTHONPATH` to the policy repo and the supplied pack's `engine`, `runner` and `checks/rc_checks` directories; use `MUJOCO_GL=egl RC_SAFETY_STOP=enforce` for the engine/recorder. Run the oracle and learned-policy comparisons with the pinned policy runtime image when available.

```sh
python -m tools.audit.validate_expert --task bolt_to_tray --noise 0.03 \
  --seeds 9000 9001 9002 9003 --max-steps 1200 --supported-only --render --out "$AUDIT/tray"
python -m tools.audit.oracle_replay "$AUDIT/tray/bolt_to_tray_0.03_9000.npz" \
  --engine-url http://127.0.0.1:8090 --log-dir "$AUDIT/oracle"
python -m tools.audit.phase_eval --serve 8091
python -m tools.audit.phase_eval --engine-url http://127.0.0.1:8091 --weights "$WEIGHTS" --out "$AUDIT/phase"
python -m tools.audit.visual_ablation --engine-url http://127.0.0.1:8091 --weights "$WEIGHTS" \
  --max-steps 180 --out "$AUDIT/vision"
python -m tools.audit.offline_phase "$AUDIT/tray/bolt_to_tray_0.03_9000.npz" --weights "$WEIGHTS"
```

The phase probe uses simulator-side state only, with phase labels heuristic rather than scores. Grasp means bilateral pad contact with a close target; pickup adds ≥3 cm body lift from reset while grasped. Multiple-goal episodes report each goal part and an any-part rate; max lift uses displacement from that part's reset height. Ablation divergence is between matched task, seed and action-query step, **not** a same-observation comparison once closed-loop trajectories diverge. BC and DAgger-1 both have `arch=bc` and no goal input, so wrong goals are a negative control for those checkpoints, not evidence about a goal-conditioned model.

The evaluated weights were read-only downloads from `zeroshot-eval-artifacts`: BC `v13-transit-dart-r3-full1000/bc/weights` (model SHA-256 `38ea90cf6313f14e94cf9a756b5e8ba4bf3d3bbe68940665f0966f46cfdd1067`), and DAgger-1 `v13-bc-dagger-r3-i1/bc/weights` (`00f782c9287224d1f9f0c6d223c78dc6f61fe83b2ca6227b1130c2420bb6c9bd`). Both use four of 16 predicted action-chunk elements.

Initial closed-loop outcomes on all four held-out tray seeds: **BC 0/4**, score 0 on every run, 35–55 steps; **DAgger-1 0/4**, score 0 on every run, 49–73 steps. These comparisons used the optional `RC_SAFETY_STOP=enforce` force/momentum/power trip. They are not official-default success rates.

DAgger-1 also scored 0 on all four public fixture seeds (90–712 steps). The DAgger-1 full phase/clamp breakdown is not included here; the one-seed matched phase probe below is complete. The pinned runtime chose its own SDK over the submitted copy for the learned-policy runs (`/submission/rc_sdk has the same name as a module in the pinned image`); the oracle's isolated policy copy used that same pinned SDK without a shadowed directory.

| Normal-image diagnostic | Grasp | Pickup | Max lift | Ending | Runner clamps |
|---|---:|---:|---:|---|---:|
| BC tray, all four seeds, 180-step cap, enforce | 0/4 | 0/4 | 0.0021 mm | 4 force stops | 0 |
| BC fixture, all four seeds, 180-step cap, enforce | 0/4 | 0/4 | 0.060 mm | 3 force stops, 1 cap | 0 |
| BC six mock tasks, all four seeds, 1,200-step cap, enforce | 0/24 | 0/24 | 47.2 mm | 24 protective stops | 15 elbow-range hits in one episode |
| DAgger-1 tray, seed 9000, 80-step cap, enforce | 0/1 | 0/1 | 0.0021 mm | Force stop at 49 | 0 |
| BC and DAgger-1 tray, seed 9000, 80-step cap, default measure | 0/2 | 0/2 | 0.0021 mm | Both reached cap | 0 |

Every step in these reports was classified as approach. The 47.2 mm mock lift was not a pickup: there was no bilateral grasp. With the 1,200-step cap all 32 BC episodes (public and mock) scored 0 and ended in protective stops: 30 force, one left plane (fixture 9002, step 230), and one J3 (`mock_washer_over_hole` 9002, with 15 elbow-range hits). Tray 9000 stopped at 53 (BC) / 49 (DAgger-1) on force in enforce mode; the default-measure reruns went past those steps, scored 0, and recorded peak averaged force of 840 N / 941 N without a grasp by step 80. This separates the mode-dependent termination from the early approach problem. It does not prove that either policy would never pick up in a full default-measure repetition. No clamp was needed to produce the public-task failures.

All five visual modes used the same 180-step cap, four held-out seeds per task, and enforce mode. Every mode scored 0 and had 0/8 grasps/pickups, no clamps, and the same maximum lifts as normal (0.0021 mm tray, 0.060 mm fixture). Every step was in approach.

| Image control | Approach steps, tray / fixture | Force stops (of 8) | Joint difference, tray / fixture (mrad) | Matched actions, tray / fixture |
|---|---:|---:|---:|---:|
| Normal | 192 / 343 | 7 | — | — |
| Black | 161 / 168 | 8 | 7.09 / 7.12 | 164 / 172 |
| Temporal shuffle | 183 / 242 | 8 | 5.26 / 4.99 | 188 / 248 |
| Episode shuffle | 222 / 285 | 8 | 2.75 / 2.55 | 196 / 224 |
| Wrong goal | 192 / 343 | 7 | 0.00 / 0.00 | 200 / 344 |

Matched gripper disagreement was zero except for fixture temporal shuffle (10.89%). Since normal also made no pickups, these differences do not measure how much vision helps pickup.

## Offline pilot (no training)

Two aligned tray/washer episodes (9000–9001) provide a small held-out check of the existing BC checkpoint. Headless phase labels are joined only on matching trajectory hashes. First-action joint MAE is against the clean label, using full-rate images; “stride 4” counts independently evaluated frames at steps divisible by four (it is **not** a retrained model).

| Phase | Full rate | Stride 4 | Joint MAE (mrad) |
|---|---:|---:|---:|
| Approach | 140 | 36 | 3.78 |
| Descent | 0 | 0 | — |
| Grasp | 3 | 1 | 3.71 |
| Lift | 40 | 11 | 7.47 |
| Transport | 88 | 20 | 8.66 |
| Alignment | 12 | 3 | 6.68 |
| Placement | 38 | 10 | 1.60 |

Equal-weight mean across occupied phases was **5.32 mrad**. The two gripper-close commands had **3/10** nearby frames left at stride 4; 11 entries into the heuristic lift phase (not 11 pickups) had **13/51** nearby frames left. Windows span ±2 steps. The heuristic assigned no descent labels and just three grasp labels; verify transition labels on more episodes before using them for balanced sampling. These two episodes do not justify a training run.

For the same 81 BC observations, holding proprioception and instruction fixed isolates image sensitivity. Reported differences are against the normal four-action chunk, before runner clamping.

| Image control | Joint difference, all (mrad) | Lift (mrad) | Transport (mrad) | Gripper disagreement |
|---|---:|---:|---:|---:|
| Black | 5.75 | 4.99 | 7.78 | 26.54% |
| Temporal shuffle | 5.04 | 4.80 | 7.39 | 2.78% |
| Episode shuffle | 3.44 | 4.66 | 5.76 | 4.32% |
| Wrong goal | 0.00 | 0.00 | 0.00 | 0.00% |

The checkpoint uses current images to change its commands. This does not establish that its visual features help it pick up or recover in closed loop.

## Decision

Do not treat the historical dataset as accepted training material and do not launch a DAgger batch on this evidence. First verify a safe success on the fixture task and replay it, then compare early-stop and failed-pickup trajectories on the pinned engine. If learner failures survive safety and preprocessing checks and the expert can demonstrably recover from those exact states without a stop, collect a small targeted correction set around descent, missed pinch and dropped-part recovery—not more generic successful rollouts.
