# Clean behaviour cloning pilot on bolt_to_tray

On eight unseen starts, the privileged MLP picked up four washers and no bolts. Visual BC at 96×54 missed every pickup. Neither policy completed the task. Even with expert observations supplied at each prediction, visual BC missed pickup on all eight. A verified early-approach recovery experiment did not improve the privileged baseline. These results support keeping the ten-demo pilot fixed for the next comparison.

## Demonstrations and oracle

The pinned a4979fc engine, RL-ground-zero expert at `03c624c`, enforced protective stops and zero DART produced ten successful training episodes, five per part. Among 81000–81023, we chose the lowest successful seed of each kind, then maximized distance in initial XY to the closest already-selected start of that kind. The first four successful development references of each kind came from the disjoint 82000–82099 allocation. Their nearest same-kind training starts were 9.5–49.3 mm away in XY. These rates describe eight expert-feasible starts. A further development bolt (82004) hit a force stop at expert tick count 42 and is scored separately. Failed collection attempts are listed in the [dataset manifest](independent_bc_clean_pilot.json).

All 1,775 training and 1,329 development ticks passed acceptance before fitting. Checks cover the 20 Hz pre-action native 640×360 RGB triplets and goal views, instructions, object geometry, joint states and targets, command bounds, hashes, scores and pickup milestones. Replaying each expert proposal through the four-step serving guard matched the recorded dispatched command. Exact dispatch and guarded replay matched every physics hash, state, score and target increment.

| Arm input to the oracle | Train stable / official | Train mean score | Dev stable / official | Dev mean score |
|---|---:|---:|---:|---:|
| Dispatched command | 10/10 · 10/10 | 102.80 | 8/8 · 8/8 | 103.56 |
| Expert proposal through serving guard | 10/10 · 10/10 | 102.80 | 8/8 · 8/8 | 103.56 |
| Measured joint displacement | 10/10 · 8/10 | 83.16 | 8/8 · 7/8 | 91.19 |

All three oracles had zero runner clamps, engine speed-scaled ticks and protective stops. Measured replay reached 36.7 mrad peak joint deviation on train and 35.7 mrad on development. Rollouts ended with the original command sequence or engine termination.

The serving guard changed **595/1,775 training proposals (33.5%)**, measured at a threshold of 1e−10 rad on any joint. Mean absolute change over every joint and tick was 0.984 mrad, with a 27.13 mrad peak. It changed 143/357 carry, 116/188 lift and 6/165 close commands. The supervised arm and gripper target is the safety-previewed expert proposal (`acts`). Both collectors and policies dispatch its guarded form (`submitted_actions` in the traces) with the 0.50 m/s flange cap. The expert additionally previews the guarded action in simulation. Runner and engine limits remain active throughout.

## Matched models and development rollouts

Both CPU fits used initialization seed 0, identical samples, 1,000 AdamW updates at peak learning rate 0.001, weight decay 0.0001, batch 32, one-cycle scheduling, 16-action targets and four actions per prediction. The visual model consumed the three policy JPEG views at 96×54, joint positions, gripper opening and instruction keywords. The private privileged diagnostic replaced image features with true object and target poses and additional robot state. The input and encoder differences limit attribution specifically to image resolution.

| Model | Train arm MAE (mrad) | Dev arm MAE (mrad) | Dev grip accuracy | Mean initial served arm MAE (mrad) |
|---|---:|---:|---:|---:|
| Privileged | 1.55 | 2.49 | 98.2% | 5.79 |
| Visual, 96×54 | 4.62 | 5.74 | 94.3% | 7.56 |

Teacher forcing supplies recorded expert observations at each chunk start while physics and guard feedback stay live. It ends at the last recorded action or earlier engine termination. Autonomous runs continue to an engine termination or the 1,200-step limit. Approach distance is the median across starts of the closest pad-midpoint-to-object distance through the expert's first closure, or through termination when earlier. Stable pickup requires both pad contacts under a close command and 3 cm lift for three consecutive ticks.

| Model and feedback | Approach (mm) | Stable bolts / washers | Transport / placement given pickup | Official success | Mean score | Protective stops |
|---|---:|---:|---:|---:|---:|---:|
| Privileged, live | 50.6 | 0/4 · 4/4 | 3/4 · 0/4 | 0/8 | 1.50 | 6/8 |
| Privileged, teacher | 33.3 | 1/4 · 1/4 | 2/2 · 1/2 | 0/8 | 1.00 | 5/8 |
| Visual, live | 240.9 | 0/4 · 0/4 | undefined | 0/8 | 0.00 | 3/8 |
| Visual, teacher | 196.2 | 0/4 · 0/4 | undefined | 0/8 | 0.00 | 5/8 |

All models commanded open at tick zero on every development start. The privileged model subsequently closed on all eight, ranging from 21 ticks early to 3 late. Visual BC closed on six, ranging from 27 ticks early to 22 late. Its maximum joint error first exceeded 1° by tick 3 on every start. Seed-level autonomous timings follow. A dash denotes no event.

| Seed | Part | Expert close | Privileged close / stable | Visual close / stable |
|---:|---|---:|---:|---:|
| 82000 | bolt | 55 | 58 / — | — / — |
| 82001 | washer | 56 | 46 / 68 | 78 / — |
| 82002 | bolt | 49 | 41 / — | 33 / — |
| 82003 | washer | 58 | 54 / 73 | — / — |
| 82005 | washer | 55 | 53 / 84 | 28 / — |
| 82006 | bolt | 55 | 51 / — | 48 / — |
| 82007 | washer | 55 | 48 / 69 | 31 / — |
| 82008 | bolt | 57 | 36 / — | 43 / — |

On four training starts (81000–81003), privileged BC picked up all four and completed one autonomously. Visual BC missed all four, including with teacher forcing. On stopped reference 82004 both baseline models reached the live engine limit with zero score. This separates three failures. Visual action fitting is insufficient even on sampled training trajectories. The privileged model struggles with bolt approach on new starts. After a washer pickup, placement remains a distinct failure.

For one concrete bolt example, 82000 required +45 mrad on joint six at tick 0. Both lying training bolts started with −45 mrad on that joint. The privileged prediction on 82000 was −31 mrad and the visual prediction was −19 mrad. The opposite initial wrist motion is consistent with sparse coverage of grasp orientations. Two other held-out lying bolts also failed despite sharing the training command sign, so this example explains only part of the bolt result.

## Controlled approach corrections

We intervened at tick 24 on the same ten training seeds. The control followed the expert prefix. The treatment followed the frozen baseline privileged policy. Both then re-entered the shared expert's pick routine, synchronized the expert's target and Cartesian setpoint to the live robot, and recomputed its hover waypoint from the live part pose. Admission required an open gripper, an undisturbed object, a hover first phase, safe substep previews, stable pickup, official success and exact dispatch replay. All twenty trajectories passed, covering 3,552 replayed ticks. At treatment handoff the maximum joint deviation from the nominal approach ranged from 9.8 to 71.4 mrad. Object translation stayed below 0.024 mm and measured opening stayed above 0.996.

Each arm contributed 24 supervised observations per seed, with a further 15 genuine expert commands to complete chunk targets. Each private privileged fit used 24 nominal and eight window samples per update. Initialization, nominal normalization, sampled indices, optimizer, update count and evaluation starts matched across arms.

| Additional window | Dev action MAE (mrad) | Live stable / official | Live mean score | Live stops | Teacher stable / official |
|---|---:|---:|---:|---:|---:|
| None, original pilot | 2.49 | 4/8 · 0/8 | 1.50 | 6/8 | 2/8 · 0/8 |
| Expert prefix | 2.73 | 2/8 · 0/8 | 1.07 | 8/8 | 4/8 · 1/8 |
| Learner prefix | 2.73 | 1/8 · 0/8 | 0.54 | 7/8 | 3/8 · 0/8 |

The corrective labels were valid and the expert recovered all ten roll-ins. Giving these early corrections one quarter of the training batch produced one fewer live pickup than the matched control. This experiment tested one pre-contact handoff and one initialization. It gives no estimate of the benefit of corrections at grasp loss or placement.

## Matched H100 resolution experiment

Both visual fits ran on one NVIDIA H100 80 GB HBM3 using PyTorch 2.14.1+cu130 in the pinned v13 image. Both used the pilot's existing BCNet, the same 1,775 training ticks, seed, optimizer, batch size, 1,000 updates and execution horizon. We verified equality of states, instructions and labels across the 18 paired archives and checked the H100 inputs against the accepted visual data. Only the resized RGB inputs differed between fits. Both checkpoints ran through the same local CPU simulator and safety guard on the eight development starts. The H100 pair below is a separate fit from the original CPU baseline above.

| Image size | Train arm MAE (mrad) | Dev arm MAE (mrad) | Dev gripper accuracy | Initial served arm MAE (mrad) |
|---|---:|---:|---:|---:|
| 96×54 | 4.62 | 5.74 | 94.3% | 7.55 |
| 256×144 | 4.76 | 5.90 | 92.6% | 6.77 |

| Image size, feedback | Approach (mm) | Closed | Close timing vs expert (ticks) | Stable pickup | Official success | Mean score | Protective stops |
|---|---:|---:|---:|---:|---:|---:|---:|
| 96×54, live | 240.7 | 6/8 | −27 to +15 | 0/8 | 0/8 | 0.00 | 3/8 |
| 256×144, live | 241.3 | 7/8 | −26 to +4 | 0/8 | 0/8 | 0.00 | 3/8 |
| 96×54, teacher | 196.3 | 5/8 | −11 to +1 | 0/8 | 0/8 | 0.00 | 5/8 |
| 256×144, teacher | 235.0 | 7/8 | −28 to 0 | 0/8 | 0/8 | 0.00 | 4/8 |

Neither model falsely commanded closure at tick 0. Every row includes four bolts and four washers. With zero pickups, conditional transport and placement have an empty denominator. The [per-seed rollout table](clean_bc_pilot_rollouts.csv) includes the original CPU baselines, paired recovery controls and H100 comparison.

Segmentation from an exact approach replay measured how much of each native view the part occupied. The table reports median native pixel counts multiplied by the policy-to-native image area ratio (0.0225 at 96×54). These are equivalent areas. Actual RGB contrast and features after resizing depend on texture, JPEG encoding and occlusion. Segmentation was used only for this diagnostic.

| Part and moment | Wrist (pixels) | Left (pixels) | Right (pixels) |
|---|---:|---:|---:|
| Bolt, reset | 23.6 | 23.2 | 34.5 |
| Washer, reset | 13.9 | 6.2 | 13.9 |
| Bolt, before expert closure | 218.8 | 21.5 | 32.1 |
| Washer, before expert closure | 88.8 | 5.0 | 13.3 |

**Recommendation.** Keep the verified ten-demo split fixed. The largest observed deficit for visual BC is during approach, including when expert observations remove feedback drift. More pixels alone did not recover pickup in this one-initialization comparison. A low-cost next test is to freeze the visual encoder and measure how accurately its features predict the object's position relative to the gripper across held-out starts, with a proprioception-only control. This would distinguish missing spatial information in the visual features from a failure to turn that information into approach commands. For the private privileged diagnostic, washer transport and placement warrant a separate post-pickup recovery test. The early approach corrections tested here give no evidence for scaling that intervention.

## Reproduction

The [frozen visual diagnostics and supervised localisation study](bc_spatial_diagnostics.md) follow up the H100 comparison on the identical split.

The [manifest](independent_bc_clean_pilot.json) identifies each native shard by private volume path and SHA-256. The private volume is `zeroshot-eval-artifacts` under `independent-bc/clean-pilot-v1`. Baseline weights and metrics are under `fit/{privileged,visual}`, the auxiliary windows under `recovery1/{expert,learner}`, and the two correction checkpoints under `fit/recovery-{expert,learner}`. Privileged weights are simulator diagnostics only.

Use the pack, environment and pinned expert from the [audit](independent_bc_dataset_audit.md). Set `PILOT` to the downloaded private prefix and `WORK` to a fresh output directory.

```sh
export PYTHONPATH="$PWD:$PWD/rc_sdk:$PACK/engine:$PACK/runner"
export RC_SAFETY_STOP=enforce MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m tools.independent_bc.accept --seed-range 81000 81999 --prepared-dir "$WORK/input" "$PILOT"/train/*.npz
python -m tools.independent_bc.accept --seed-range 82000 82099 --prepared-dir "$WORK/input" "$PILOT"/dev/*.npz
for kind in privileged visual; do
    python -m tools.independent_bc.train --kind "$kind" --train "$WORK"/input/81*.npz --heldout "$WORK"/input/82*.npz --out "$WORK/$kind"
    python -m tools.independent_bc.evaluate_paired --weights "$WORK/$kind" --prepared-dir "$WORK/input" "$PILOT"/dev/*.npz
done
python -m tools.independent_bc.recovery --weights "$WORK/privileged" --expert "$EXPERT" --out "$WORK/windows" "$PILOT"/train/*.npz
for prefix in expert learner; do
    python -m tools.independent_bc.train --kind privileged --train "$WORK"/input/81*.npz --heldout "$WORK"/input/82*.npz --auxiliary "$WORK/windows/$prefix"/*.npz --out "$WORK/recovery-$prefix"
done
python -m tools.independent_bc.visibility "$PILOT"/dev/*.npz
python -m tools.independent_bc.resize_verified --manifest docs/independent_bc_clean_pilot.json --root "$PILOT" --out "$WORK/input256"
# Run both fits in the same H100 environment, then evaluate both on the same simulator host.
for pair in '96 input' '256 input256'; do
    set -- $pair
    python -m tools.independent_bc.train --kind visual --train "$WORK/$2"/81*.npz --heldout "$WORK/$2"/82*.npz --out "$WORK/h100/visual-$1"
done
for pair in '96 input' '256 input256'; do
    set -- $pair
    python -m tools.independent_bc.evaluate_paired --weights "$WORK/h100/visual-$1" --prepared-dir "$WORK/$2" "$PILOT"/dev/*.npz
done
```

The private artifact prefix also contains the two H100 checkpoints in `h100/visual-{96,256}` and the native visibility measurements in `meta/visibility.jsonl`.
