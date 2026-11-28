# Phase 1: perception dataset and pose model

This report covers perception only. No policy or scripted-expert integration was implemented.

## Data and label validation

All rendering used the official v13 engine. Each sample resets `TabletopEnv` with the public profile and an explicit room, with all four rooms (`industrial_bay`, `office`, `real_cell`, and `workshop`) represented. Current images use the engine's three native 640×360 observation views; goal images come from `env.spec.episode_goal.frames()`. Wrist-hover views set arm qpos, call `mj_forward`, and use `env._obs()` without stepping physics. Side-camera jitter is the public profile's ±1.5 cm / ±1.5°.

The final private dataset is `perception-v1/sanity-fixed-20261128` in Modal volume `zeroshot-eval-artifacts`:

| Split | Scenes | Records | Seeds | View groups |
|---|---:|---:|---|---|
| Train | 2,100 | 4,200 | 30000–30099 | 1,491 current-wrist; 609 current-home; 2,100 train-goal |
| Eval | 384 | 1,152 | 32000–32015 | 384 each current-home, current-wrist, and goal |

Training data covers the two public tasks, the full `infra/training_pack.py` task set, and training-only pose-coverage scenes, including clutter and same-type/different-size nuts (M24 and M30). The `multi_nut` family (`train_multi_nut_0..2`) is withheld from training and evaluated on the disjoint eval seeds. No mock-pack tasks or reserved seeds were used. A fixed slot per kit SKU distinguishes parts by size; per-scene SKU uniqueness was checked.

Labels include world and fixture-relative part poses, fixture pose, presence, bolt axis, symmetry-aware nut yaw, pose class, arm qpos, camera diagnostics, and wrist-frame offset to the original seat/part target (not the raised hover point). The split is passed explicitly to each record and checked against its shard. The final generation reported no errors. Across 1,875 IK requests, residual error was 0.483 mm median, 1.338 mm p90, and 4.436 mm maximum.

Projection overlays for left/right current and goal views were visually checked; visible part projections aligned with the corresponding objects. Evidence:

- `/home/ubuntu/perception-v1-evidence/sanity-fixed-20261128/overlays/`
- Final dataset manifest and shards: private volume path `perception-v1/sanity-fixed-20261128/`

Two label issues were found and corrected before the final dataset/model runs: current train-view groups had been assigned the eval split by group name, and wrist offsets had measured the raised hover point rather than the seat/part target. The final shard split assertions and non-zero wrist target labels were checked.

## Model and run configuration

The model uses a shared ImageNet-pretrained ResNet-18 over the three views at 384×216, concatenated with arm qpos, with heads for fixture pose, SKU presence, fixture-relative part position, bolt axis, symmetry-aware yaw, pose class, and wrist target offset. Training used AdamW (learning rate 0.0003), batch 16, and brightness/contrast/color, small-crop, and Gaussian-blur augmentations. Loss weights were 100 for fixture xy, 3 for fixture yaw, 1 for presence, 100 for fixture-relative part position, 1.5 for bolt axis, 1.5 for nut yaw, 0.75 for pose class, and 100 for wrist offset. Training ran on Modal's A10 fallback; all reported GPU names and times are from the run metrics.

| Run | Data / steps | GPU; train wall / Modal run wall | Estimated Modal compute | Result |
|---|---|---|---:|---|
| Pre-fix diagnostic (`sanity-20261128-1452`) | Earlier dataset; 500 steps, batch 16, 384×216 | NVIDIA A10; 55.16 s train time; run wall unavailable | At least ~$0.027 from measured train time; total not recoverable | Remote training wrote metrics/checkpoint, but client result retrieval failed with `DeserializationError` because local `torch` was unavailable. Its saved metrics had 48.57/70.70/33.07 mm fixture-xy medians (home/wrist/goal), 170.17 mm wrist-offset median, and zero held-out-family presence recall. Dataset split/wrist-label issues made this run invalid for evaluation. |
| Corrected small training | 2,100 train scenes / 384 eval scenes; 2,000 steps, batch 16, 384×216 | NVIDIA A10; 205.15 s / 275.27 s | ~$0.133 | Completed; fixture median remained 24.53–28.01 mm by view, so failed the <10 mm scale-up gate. |
| Longer small-data training | Same data; 8,000 steps, batch 16, 384×216 | NVIDIA A10; 805.89 s / 825.55 s | ~$0.398 | Completed; fixture median improved to 15.08–22.71 mm, but still failed the gate and wrist errors remained far outside tolerance. |
| Longer small-data training | Same data; 20,000 steps, batch 16, 384×216 | NVIDIA A10; 2,167.03 s / 2,188.26 s | ~$1.054 | Final checkpoint and metrics saved; fixture median remained 13.61–14.49 mm. No scale-up was run. |

### Data generation runs

| Run | Data / config | GPU; wall time | Estimated Modal compute | Result |
|---|---|---|---:|---|
| First attempt | L4-only generation, private tag `small/` | L4 capacity wait; no successful run wall | Unknown | Stopped after waiting for capacity. Retrying the non-empty tag failed with `FileExistsError`; the partial private path was left untouched. |
| Intermediate dataset | `sanity-offset-v2-20261128`: same 2,100 train / 384 eval scenes, seeds, 21 train tasks, and four rooms as the final run; 640×360 JPEG quality 90 | GPU and run wall not retained in the local evidence | Not available | Dataset rendered, but the split-label issue was subsequently found; this tag is not used for the reported model results. |
| Final corrected dataset | `sanity-fixed-20261128`: same data size/configuration | NVIDIA A10G; 305.67 s | ~$0.120 | Final dataset; empty error list, validated splits and target labels, overlays checked. |

The 21 training tasks are the two public tasks, the non-held-out tasks from `infra/training_pack.py`, and four custom pose-coverage tasks. The eval task set also includes the three held-out `multi_nut` tasks.

For the corrected 2,000-step run, the measured wrist-target offset median/p90 was 26.30/52.16 mm, with 0% of 148 nut-pocket and 33 bolt-hole examples within tolerance. Full historical JSON metrics are preserved locally at:

- `/home/ubuntu/perception-v1-evidence/sanity-fixed-20261128/metrics.json` (2,000 steps)
- `/home/ubuntu/perception-v1-evidence/sanity-fixed-20261128/metrics-8000.json`
- `/home/ubuntu/perception-v1-evidence/sanity-fixed-20261128/metrics-20000.json` (final)
- `/home/ubuntu/perception-v1-evidence/sanity-20261128-1452/metrics.json` (invalid pre-fix diagnostic)

Modal run pages for the 8,000- and 20,000-step runs:

- [8,000 steps](https://modal.com/apps/zeroshot/main/ap-5zUjJl3VXIOdwjsULuF1sk)
- [20,000 steps](https://modal.com/apps/zeroshot/main/ap-y8abwfSD6yCfzMhbXtI1xv)

## Final held-out metrics

All errors below are median/p90 on the 384 held-out eval records in each view group. Part xy and z are fixture-relative millimetres. Axis/yaw errors are degrees; presence values are accuracy/precision/recall/F1.

| View group | Fixture xy (mm) | Fixture yaw (°) | Presence (acc/prec/rec/F1) | Pose-class accuracy | Bolt axis (°) | Nut symmetry yaw (°) |
|---|---:|---:|---:|---:|---:|---:|
| Current-home | 13.83 / 28.72 | 1.58 / 4.54 | 0.946 / 0.939 / 0.843 / 0.889 | 0.982 | 6.07 / 18.98 | 5.46 / 18.89 |
| Current-wrist | 14.49 / 31.91 | 2.04 / 5.18 | 0.937 / 0.920 / 0.827 / 0.871 | 0.967 | 7.02 / 24.40 | 5.41 / 20.64 |
| Goal | 13.61 / 26.49 | 2.37 / 5.58 | 0.945 / 0.929 / 0.849 / 0.887 | 0.974 | 1.46 / 7.38 | 0.31 / 20.53 |

| View group | Shape | Fixture-relative xy (mm) | Fixture-relative z (mm) |
|---|---|---:|---:|
| Current-home | Bolt | 38.14 / 74.49 | 3.11 / 8.36 |
| Current-home | Nut | 44.59 / 180.79 | 3.53 / 9.40 |
| Current-home | Washer | 49.64 / 197.80 | 2.56 / 5.80 |
| Current-wrist | Bolt | 41.10 / 87.01 | 3.86 / 11.12 |
| Current-wrist | Nut | 50.39 / 189.53 | 3.65 / 10.24 |
| Current-wrist | Washer | 55.39 / 208.69 | 2.72 / 6.84 |
| Goal | Bolt | 23.66 / 54.94 | 4.82 / 10.45 |
| Goal | Nut | 20.73 / 151.25 | 4.80 / 12.66 |
| Goal | Washer | 39.79 / 164.83 | 3.11 / 8.48 |

The current-wrist target-offset error is 15.86/30.50 mm median/p90. Within the labelled tolerance examples, the hit rates are 0/148 for nut pockets (±2.5 mm) and 0/33 for bolt holes (±2 mm).

### Held-out `multi_nut` family

This task-family holdout has 48 records per view group, across all four rooms.

| View group | Fixture xy (mm) | Fixture yaw (°) | Presence (acc/prec/rec/F1) | Nut xy (mm) | Washer xy (mm) |
|---|---:|---:|---:|---:|---:|
| Current-home | 13.29 / 31.19 | 2.10 / 4.18 | 0.821 / 0.543 / 0.417 / 0.472 | 111.80 / 191.57 | 127.62 / 306.65 |
| Current-wrist | 12.51 / 32.37 | 2.39 / 5.12 | 0.827 / 0.573 / 0.392 / 0.465 | 109.26 / 211.26 | 179.98 / 264.80 |
| Goal | 13.65 / 28.52 | 2.04 / 5.22 | 0.782 / 0.422 / 0.358 / 0.387 | 20.10 / 166.56 | 80.71 / 149.32 |

Held-out wrist-target error is 13.31/28.44 mm median/p90; 0/32 nut-pocket examples met ±2.5 mm. This holdout contains no bolt examples, so its bolt metrics are not applicable.

## Cost estimates and decision

No actual dollar charges were captured. Estimates use Modal's published rates on 2026-11-28 ([pricing](https://modal.com/pricing)): A10/A10G $0.000306/GPU-second, CPU $0.0000131/core-second, and memory $0.00000222/GiB-second. Data-generation functions requested 4 CPU and 16 GiB; training functions requested 8 CPU and 32 GiB. Estimates multiply each run's Modal `run_wall_s` by those allocated resource rates. They exclude volume/network charges and any billing differences; they are estimates, not invoiced amounts. The L4-queued first generation attempt was stopped without a successful run; its cost is unknown. A retry on the non-empty `small` artifact tag failed before generation.

The final 20,000-step model still misses the original fixture gate (all view-group medians exceed 10 mm), and wrist target errors are several times larger than the nut/bolt tolerances. Therefore the planned ~20k-scene generation and H100 training were not started. No policy/expert work was done.

## Final artifact locations

- Dataset: private Modal volume `zeroshot-eval-artifacts`, `perception-v1/sanity-fixed-20261128/`
- Final checkpoint: private Modal volume `perception-v1/sanity-fixed-20261128/checkpoints/pose_model.pt`
- Final metrics: private Modal volume `perception-v1/sanity-fixed-20261128/checkpoints/metrics.json`
- Local overlay and metrics evidence: `/home/ubuntu/perception-v1-evidence/sanity-fixed-20261128/`

## Phase 1b — keypoint heatmaps and camera geometry

### Camera prerequisite and implementation

The v13 engine check passed before Phase 1b work continued. The wrist camera is mounted rigidly on `tool0`; per-episode camera offsets are applied only to `left` and `right`. Across 16 episodes and four arm qpos configurations per episode, the wrist-camera pose matched mount-body FK to a maximum position residual of `1.11e-16 m` and rotation residual of `5.12e-6°`. Its `fovy=61.1°` and native `640×360` resolution are fixed, giving `fx=fy=304.9705 px`. No wrist jitter was found.

`perception/keypoint_net.py` adds a shared-weight ResNet-18/FPN per-view heatmap model, fully convolutional at stride 4 on native `640×360` inputs. Its 36 channels cover six seat-mouth centers, tray center, four fixture corners, 13 SKU centers, six bolt head/tip points, and six nut hex corners. Gaussian targets use σ=2 output pixels; targets are emitted only when in frame and in front of the camera. No depth/segmentation visibility pass was added; occlusion is not explicitly masked. Decoding is argmax plus a local 5×5 soft-argmax.

`perception/geometry.py` is NumPy-only: camera projection/back-projection, fixed wrist FK composition, robust weighted fixture fitting, nominal side-camera estimates, and multi-view triangulation. `fixture_geometry.json` vendors the fixture/seat planes; `part_geometry.json` vendors SKU-specific resting heights. Plane estimates cover lying, standing, and on-edge parts; leaning/seated parts use triangulation. Side-view back-projection deliberately uses nominal extrinsics, so it is coarse under side-camera jitter.

`infra/pose_data.py` now labels every view using its actual episode camera pose, including side-camera jitter. It renders in-process without physics stepping, saving judged-path EGL frames as q=90 JPEG shards. It retains all four rooms, clutter and size-distinct same-type parts, and uses `train_multi_nut_*` only in the held-out family. The scaled split has 70.5% wrist-hover current views; hover targets are sampled 8–35 cm above seats/parts, with randomized yaw, ≤15° tilt, and central-60%-of-frame projection constraints. Data remains in the private Modal volume; no datasets or weights were added to Git.

### Sanity generation and projected-label visual check

| Run | Modal run | Configuration/result | Wall time | Estimated cost |
|---|---|---|---:|---:|
| `phase1b-sanity-1795884549` | `ap-81GWtyNrqOh8NCSJrUiwPW` | A10; 21 train scenes / 42 records and 24 eval scenes / 72 records; all four rooms; no errors | 23.19 s | ~$0.009 |

The 36 sanity hover checks measured camera height min/median/max `0.0815/0.2070/0.3456 m`, tool tilt median/p90/max `6.30/12.62/13.91°`, and projected target fractions spanning `u=0.2046–0.7918`, `v=0.2070–0.7988`. IK position residual was `0.0695/0.1360/0.4368 mm` median/p90/max for this sample. Four overlays were visually checked and the markers aligned with the visible features:

- `/home/ubuntu/perception-v1-evidence/phase1b-sanity-1795884549/overlays/overlays/keypoints-bolt_to_tray-30000-wrist-wrist.png`
- `/home/ubuntu/perception-v1-evidence/phase1b-sanity-1795884549/overlays/overlays/keypoints-bolt_to_tray-30000-wrist-left.png`
- `/home/ubuntu/perception-v1-evidence/phase1b-sanity-1795884549/overlays/overlays/keypoints-bolt_to_tray-30000-goal-wrist.png`
- `/home/ubuntu/perception-v1-evidence/phase1b-sanity-1795884549/overlays/overlays/keypoints-bolt_to_tray-30000-goal-left.png`

### Generation attempts and scaled dataset

Two initial scale attempts exposed rare hover-pose failures. Run `ap-SWUPP0sxmZo813oRIuNSqX` (`phase1b-scale-1795884663`; app interval 49 s) failed with `hover target fell outside the central 60% of the wrist frame`. Run `ap-iS8p7u2NAdaCOQlZvuWWfK` (`phase1b-scale-retry-1795884800`; app interval 54 s) failed with `engine-model pose IK missed hover target: 0.033 m, 5.6 deg`. Pixel-placement correction and retries across target, clearance, yaw, and tilt were added. A separate local IK smoke check then solved 659 placements with no failures in 58.79 s; its RNG sequence was not an exact replay of production eval.

| Run | Modal run | Configuration/result | Wall time | Estimated cost |
|---|---|---|---:|---:|
| First scale attempt | `ap-SWUPP0sxmZo813oRIuNSqX` | Failed on central-frame guard; 6 A10 worker containers | 49 s app interval | ~$0.12 upper bound |
| Retry | `ap-iS8p7u2NAdaCOQlZvuWWfK` | Failed on IK reachability; 6 A10 worker containers | 54 s app interval | ~$0.13 upper bound |
| `phase1b-scale-final-1795885005` | `ap-Z8OPdvuHKHRuRa8Qp5ZCW1` | 24 A10 task workers, 6 containers; 19,992 train scenes / 39,984 records and 384 eval scenes / 1,152 records; no generation errors | 622.64 s | ~$1.47 upper bound |

The successful train split uses seeds 30000–30951 across 21 task IDs; the eval split uses seeds 32000–32015 across 24 task IDs and holds out `multi_nut`. Train current views comprise 14,093 wrist-hover and 5,899 home records (70.5%/29.5%); there are 19,992 goal records. Eval has 384 records each for current-home, current-wrist, and goal, with 96 scenes per room in the eval split. Each room has 4,998 train scenes. The generator recorded 14,477 hover IK residuals: `0.0699 mm` median, `0.1794 mm` p90, `18.443 mm` maximum. The maximum is below the generator's 20 mm rejection threshold; it is a tail diagnostic, not evidence that every hover reached its requested pose to sub-mm precision.

### H100 training and held-out metrics

The 100-step H100 smoke (`ap-D2y0TxfdrPFwD5O6U9zQwt`, sanity tag, batch 4) completed in 11.33 s of function wall time (6.19 s training loop). Its 128-record validation error was 259.98 px; this only exercised the training/evaluation code and is not a model-quality result. The scaled run trained on the full dataset with batch 16, AdamW at `2e-4`, weighted sigmoid heatmap MSE, and brightness/contrast/color jitter, small crops with point transforms, and Gaussian blur. It requested 20,000 steps and early-stopped at 8,000 after four stale validation checks. The selected checkpoint is the best state at step 6,000 (`2.005 px` on the 128-record monitor); step 8,000 measured `1.999 px`, an improvement smaller than the configured `0.01 px` minimum delta. Validation error improved from `36.72 px` at step 500 to about `2 px` at the plateau.

| Run | Modal run | Configuration/result | Function wall time | Estimated cost |
|---|---|---|---:|---:|
| H100 smoke | `ap-D2y0TxfdrPFwD5O6U9zQwt` | 100 steps, batch 4; code-path smoke only | 11.33 s | ~$0.015 |
| Scaled H100 train/eval | `ap-oHO9RJUYkwnY2y838CXUF5` | 8,000 completed / 20,000 requested steps, batch 16; selected best state at step 6,000 | 1,136.86 s (685.93 s training loop) | ~$1.53 |
| Post-hoc held-out evaluation | `ap-Uja44nzAvGnWeB5PgMlhlB` | H100, batch 16; reused selected checkpoint, added nut-yaw metrics by view group; no retraining | 138.33 s | ~$0.186 |

All pixel errors below are median/p90 in input-image pixels over visible labelled points. The standard eval includes held-out seeds and all four rooms; the `multi_nut` family is also reported separately below.

| View group | Left | Right | Wrist |
|---|---:|---:|---:|
| Current-home | 0.59 / 1.69 | 0.50 / 1.19 | 0.67 / 1.73 |
| Current-wrist | 0.68 / 2.40 | 0.61 / 2.09 | 2.41 / 21.72 |
| Goal | 0.67 / 1.57 | 0.57 / 1.23 | 0.60 / 1.67 |

Wrist-hover geometry on the full eval set:

| Metric | Count | Median / p90 |
|---|---:|---:|
| Back-projected seat-center xy error | 1,069 seat points | 1.86 / 5.09 mm |
| Robust fixture-fit xy error | 215 fits | 1.29 / 3.18 mm |
| Robust fixture-fit yaw error | 215 fits | 0.41 / 1.32° |
| Triangulated nut symmetry-yaw error in current-wrist records | 280 nuts | 9.25 / 24.57° |
| Nut-pocket tolerance hit rate (±2.5 mm) | 364 / 549 | 66.3% |
| Bolt-hole tolerance hit rate (±2 mm) | 291 / 520 | 56.0% |

The current-wrist nut-yaw estimate triangulates the predicted center and hex-corner keypoints from at least two of the three views in each wrist-hover record, using the actual episode camera poses. It is a multi-view result on wrist-hover samples, not a wrist-camera-only yaw estimate. Across all eligible eval records, triangulated nut-yaw median/p90 by group is current-home `8.59/22.56°` (384), current-wrist `9.25/24.57°` (280), and goal `1.96/7.35°` (428).

Part-center xy error using SKU resting-height planes, median/p90:

| Shape | Count | Wrist-hover error (mm) |
|---|---:|---:|
| Bolt | 112 | 3.70 / 13.12 |
| Nut | 212 | 2.05 / 11.02 |
| Washer | 155 | 1.28 / 4.67 |

Room and hover-height breakdowns for wrist-hover seat-center error; fixture-fit xy and yaw are shown alongside. Counts are labelled seat points and fixture fits, respectively.

| Breakdown | Seat xy median / p90 (mm) | Fixture xy median / p90 (mm) | Fixture yaw median / p90 (°) |
|---|---:|---:|---:|
| Industrial bay | 1.84 / 4.45 | 1.15 / 2.29 | 0.34 / 1.16 |
| Office | 1.91 / 5.53 | 1.41 / 3.78 | 0.39 / 1.29 |
| Real cell | 1.86 / 4.43 | 1.29 / 3.16 | 0.45 / 1.32 |
| Workshop | 1.76 / 5.18 | 1.24 / 3.20 | 0.62 / 1.41 |
| 8–15 cm | 1.97 / 4.66 | 1.60 / 3.32 | 0.65 / 1.44 |
| 15–25 cm | 1.71 / 4.03 | 1.19 / 2.63 | 0.40 / 1.18 |
| 25–35 cm | 1.94 / 6.28 | 1.19 / 4.02 | 0.35 / 1.28 |

Nominal-side-camera estimates on current-wrist records remain coarse. Left-view fixture-fit xy error is `46.62/92.07 mm` median/p90 versus `20.71/36.11 mm` for right. Part-center xy median/p90 is left: bolt `53.86/152.49 mm`, nut `48.96/146.07 mm`, washer `43.16/134.96 mm`; right: bolt `22.50/36.10 mm`, nut `23.74/37.16 mm`, washer `23.63/39.86 mm`. Multi-view triangulation is much better when parts are visible in at least two views: bolt `1.55/4.08 mm`, nut `1.16/3.42 mm`, washer `0.92/3.10 mm`; triangulated nut symmetry-yaw error is `4.61/20.81°`.

### Held-out `multi_nut` family and gate

The held-out family contains 48 scenes, across all four rooms. Wrist-camera pixel error is `0.65/6.42 px` for current-home, `2.65/51.48 px` for current-wrist, and `0.55/1.42 px` for goal (median/p90). Its wrist-hover seat-center xy error is `2.07/7.83 mm` (139 points), fixture-fit xy is `1.80/4.80 mm` (28 fits), and fixture-fit yaw is `0.57/1.83°`. Current-wrist triangulated nut-yaw error is `9.19/24.10°` (89 nuts). Nut-pocket and bolt-hole rates are 44/75 (58.7%) and 28/64 (43.8%). Multi-view part-center xy is `1.07/2.39 mm` for nuts and `0.86/2.84 mm` for washers; triangulated nut-yaw error across all record groups is `5.45/20.68°`. The family’s wrist-hover seat median/p90 by room is industrial bay `1.67/3.48 mm`, office `3.66/15.70 mm`, real cell `2.71/8.26 mm`, and workshop `1.64/14.13 mm`; by hover height it is 8–15 cm `2.15/82.39 mm`, 15–25 cm `1.75/3.67 mm`, and 25–35 cm `2.82/17.82 mm`.

**The next-phase gate did not pass:** overall wrist-hover seat xy is `1.86 mm` median / `5.09 mm` p90, versus required ≤1.5 / ≤2.5 mm. Current-wrist wrist-camera keypoint p90 is also 21.72 px, with the p90 dominated by a long error tail; the nut-pocket and bolt-hole hit rates are 66.3% and 56.0%. This establishes that the keypoint-plus-geometry path improves the precision route but does not yet meet the specified tolerance gate. No policy or expert integration was started.

### Cost basis, artifacts, and cleanup

No actual dollar charges were captured. Estimates use Modal's published rates checked on 2026-11-28: A10G `$0.000306/GPU-s`, H100 `$0.001097/GPU-s`, CPU `$0.0000131/core-s`, and memory `$0.00000222/GiB-s`. For the parallel scale-generation estimate, the 622.64 s wall time is multiplied by six concurrent A10 worker allocations (4 CPU, 16 GiB each), giving a conservative upper bound of ~$1.47; the failed-attempt bounds similarly use six workers for their app intervals. Training estimates use the full function wall time and its allocation (H100, 8 CPU, 64 GiB). Volume/network charges and actual billing differences are excluded; estimates are not invoices.

- Dataset: private Modal volume `zeroshot-eval-artifacts`, `perception-v1/phase1b-scale-final-1795885005/`
- Checkpoint: private Modal volume `perception-v1/phase1b-scale-final-1795885005/checkpoints/keypoint_model.pt`
- Full metrics JSON: private Modal volume `perception-v1/phase1b-scale-final-1795885005/checkpoints/keypoint_metrics.json`
- Local metrics evidence: `/home/ubuntu/perception-v1-evidence/phase1b-scale-final-1795885005/keypoint_metrics_with_yaw.json`

All Modal runs owned by Phase 1b completed or stopped; no Modal apps were left running.

## Milestone 2: shared skills and in-policy perception expert

### HOME_Q and shared-skill regression

The first-observation initialization was checked empirically across 12 resets (four rooms and seeds 9100–9102). `encode_proprio(raw)["joint_pos"]` matched the engine's initial `env.target` within `4.4210e-7 rad` maximum absolute error. The measured HOME_Q was:

```text
[-2.9320279894, -1.2789594200, -2.0761594421,
 -1.3655259242,  1.5704740051,  0.6151733070]
```

The policy therefore initializes its commanded target from the first observation's measured q, not from an API-document constant. The self-test constant is consistent with this measurement; the differing API-document vector is not used.

The expert skills were moved from `tools/expert.py` into `policy/skills.py`, with shared generator skills, a `PrivilegedWorld` adapter and a perception-backed `PerceivedWorld`. The expert driver now owns only CLI/recording and its engine executor. The required post-refactor replay used the same 40 rows as the baseline (five tasks × seeds 9100–9107); all success flags, step counts, and scores matched exactly (score tolerance `1e-9`).

| Task | Episodes | Completion | Mean score | Mean steps |
|---|---:|---:|---:|---:|
| `bolt_to_tray` | 8 | 7/8 (87.5%) | 90.8257 | 183.375 |
| `bolt_and_nut_to_fixture` | 8 | 3/8 (37.5%) | 32.9965 | 745.125 |
| `train_stand_0` | 8 | 7/8 (87.5%) | 69.3487 | 493.750 |
| `train_washer_bolt_2` | 8 | 8/8 (100%) | 85.2353 | 394.375 |
| `train_multi_nut_1` | 8 | 8/8 (100%) | 83.5193 | 309.375 |

The post-refactor replay took 26.67 s. Per-episode baseline and replay rows are `/home/ubuntu/perception-v1-evidence/milestone2/expert_regression_pre.json` and `/home/ubuntu/perception-v1-evidence/milestone2/expert_regression_post.json`.

The original staged FK check covered 1,000 random q configurations but compared standalone `robot_spec()` models, both with `base_link` at z=0; it did not include the scene's 0.187 m tabletop base elevation. Its zero position residual was therefore not an engine-world FK verification. The corrected actual-engine comparison is recorded below.

### Policy implementation and self-test

`policy/perceive_expert.py` adds `PerceiveExpertPolicy` under schema v3 without changing the default `manifest.json`. The separate `manifest.perceive_expert.json` is used for this entrypoint. It processes all six views before planning, assigns the goal from goal-view geometry plus instruction text, seeds q tracking from measured first-observation proprioception, clamps each joint delta to ±0.05 rad, and performs wrist-only re-observation before grasps and placements. The keypoint model uses CUDA when available and CPU otherwise. The evaluator-only diagnostic stream is not imported by the policy.

The official v13 image self-test ran against an alternate submission root whose `manifest.json` selects the new policy, with `weights_stage` mounted read-only at `/weights`: **10 passed, 0 skipped, 0 notes — ALL PASS**. The final run after the wrist refinement and length-check fix reported load in 5.9 s and first step-0 act in 555 ms (an earlier run was 6.4 s / 636 ms). The default manifest was left unchanged. Targeted shared-skill and evaluator-diagnostics tests passed in the same image (4 tests).

The host-side attempt to run the broader `infra.test_eval` suite was not a valid verification environment: the engine virtualenv lacks `torch` and its `PYTHONPATH` lacked `rc_runner`. The focused tests were rerun in the official v13 image and passed. No code change was made to bypass that environment mismatch.

### Held-out `bolt_to_tray` evaluation

The official v13 image ran `bolt_to_tray` for held-out seeds 9100–9119 and benchmark seeds 9000–9003, with a privileged expert on the identical seeds. The policy used the Phase 1b keypoint checkpoint and staged FK/geometry under `/weights`; the Modal policy worker used an NVIDIA A10, 4 CPU cores, and 16 GiB. The run is Modal app `ap-l4qIqFIafRN57KYQiZZJv3`.

The policy scored **0/24 completions** (mean score 0.00): 23 runs ended at `no_grasp` and seed 9115 timed out at 277 steps (the other runs reached the 1,200-step limit). Evaluator-only diagnostics recorded no bilateral pad contact, no pickup, no placement, and maximum target lift below `4.43e-6 m` in all runs. The failure is localized to the grasp stage by the evaluator, not to `/act` latency: cumulative `/act` time was 71.79 s across 27,877 calls, aggregate p95 was 3.3 ms, and per-run p95 was 3.0–3.8 ms. The seed 9115 timeout also coincided with one policy restart. The available trace does not establish whether the underlying cause is localization, grasp geometry, or motion execution; no causal claim is made.

The privileged expert completed **22/24** (mean score 95.60): held-out 9100–9119 was 18/20 (mean 93.88), and benchmark 9000–9003 was 4/4 (mean 104.19). It failed seed 9102 at `misplaced` and seed 9114 at `dropped`. It also registered a suspected drop during transport on successful seed 9104, but ultimately placed the part. The user-directed continuation gate was not met, so `bolt_and_nut_to_fixture` and the mock pack were not run.

| Seed | Policy score / complete (steps) | `/act` total, p95 | Failure stage | Expert score / complete (steps) | Direct wall | Failure stage |
|---:|---:|---:|---|---:|---:|---|
| 9000 | 0.00 / 0 (1200) | 3.463s, 3.7ms | no_grasp | 104.53 / 1 (155) | 0.671s | — |
| 9001 | 0.00 / 0 (1200) | 3.221s, 3.3ms | no_grasp | 103.89 / 1 (162) | 0.861s | — |
| 9002 | 0.00 / 0 (1200) | 3.288s, 3.6ms | no_grasp | 104.90 / 1 (151) | 0.648s | — |
| 9003 | 0.00 / 0 (1200) | 3.246s, 3.5ms | no_grasp | 103.45 / 1 (167) | 0.840s | — |
| 9100 | 0.00 / 0 (1200) | 3.252s, 3.5ms | no_grasp | 105.29 / 1 (147) | 0.661s | — |
| 9101 | 0.00 / 0 (1200) | 3.003s, 3.1ms | no_grasp | 103.71 / 1 (164) | 0.817s | — |
| 9102 | 0.00 / 0 (1200) | 2.888s, 3.0ms | no_grasp | 4.06 / 0 (260) | 1.079s | misplaced |
| 9103 | 0.00 / 0 (1200) | 2.957s, 3.0ms | no_grasp | 103.80 / 1 (163) | 0.865s | — |
| 9104 | 0.00 / 0 (1200) | 3.095s, 3.3ms | no_grasp | 97.46 / 1 (253) | 1.130s | — |
| 9105 | 0.00 / 0 (1200) | 2.914s, 3.0ms | no_grasp | 103.45 / 1 (167) | 0.913s | — |
| 9106 | 0.00 / 0 (1200) | 2.997s, 3.2ms | no_grasp | 105.29 / 1 (147) | 0.651s | — |
| 9107 | 0.00 / 0 (1200) | 3.054s, 3.1ms | no_grasp | 103.54 / 1 (166) | 0.849s | — |
| 9108 | 0.00 / 0 (1200) | 3.351s, 3.8ms | no_grasp | 104.62 / 1 (154) | 0.663s | — |
| 9109 | 0.00 / 0 (1200) | 3.005s, 3.1ms | no_grasp | 103.54 / 1 (166) | 0.897s | — |
| 9110 | 0.00 / 0 (1200) | 3.023s, 3.1ms | no_grasp | 105.39 / 1 (146) | 0.631s | — |
| 9111 | 0.00 / 0 (1200) | 3.268s, 3.5ms | no_grasp | 103.80 / 1 (163) | 0.829s | — |
| 9112 | 0.00 / 0 (1200) | 3.016s, 3.3ms | no_grasp | 105.39 / 1 (146) | 0.599s | — |
| 9113 | 0.00 / 0 (1200) | 2.952s, 3.2ms | no_grasp | 103.45 / 1 (167) | 0.814s | — |
| 9114 | 0.00 / 0 (1200) | 2.962s, 3.2ms | no_grasp | 4.07 / 0 (261) | 1.058s | dropped |
| 9115 | 0.00 / 0 (277) | 0.671s, 3.1ms | timeout | 103.71 / 1 (164) | 0.819s | — |
| 9116 | 0.00 / 0 (1200) | 3.112s, 3.4ms | no_grasp | 105.29 / 1 (147) | 0.630s | — |
| 9117 | 0.00 / 0 (1200) | 2.912s, 3.1ms | no_grasp | 103.54 / 1 (166) | 0.864s | — |
| 9118 | 0.00 / 0 (1200) | 3.005s, 3.2ms | no_grasp | 104.71 / 1 (153) | 0.630s | — |
| 9119 | 0.00 / 0 (1200) | 3.136s, 3.2ms | no_grasp | 103.45 / 1 (167) | 0.846s | — |

The policy worker wall time was 532.21 s; the privileged worker took 27.99 s. Estimated Modal cost is approximately **$0.21 total**: policy A10 plus 4 CPU/16 GiB for its wall time, and expert 4 CPU/16 GiB for its wall time, using the rate basis above. Actual billing and volume/network charges were not captured. Startup/three-act warmup took 10.1/0.9 s; one restart recorded 4.28 s ready and 0.61 s warmup. No videos or frames were saved by this harness; the saved evidence is:

- Full policy/expert per-run result JSON: `/home/ubuntu/perception-v1-evidence/milestone2/bolt_to_tray_policy_vs_expert.json`
- Evaluator-only diagnostics trace: `/home/ubuntu/perception-v1-evidence/milestone2/perceive_expert_diagnostics.jsonl`
- Policy HTTP log: `/home/ubuntu/perception-v1-evidence/milestone2/perceive_expert_policy.log`
- Engine log: `/home/ubuntu/perception-v1-evidence/milestone2/perceive_expert_engine.log`

The diagnostic trace was produced outside the policy process and was not passed to its inputs, responses, logs, or submission files.

### Wrist-hover refinement follow-up

After the 24-seed Modal result, wrist target refinement was extended to back-project the selected part center (and bolt head/tip when visible) from averaged wrist-camera keypoints onto the known lying plane. The first local v13 smoke at seed 9000 exposed a `KeyError: 'length'`: the staged part geometry contains resting heights and shape metadata but no `length` field. The check was changed to compare the wrist-derived bolt axis length to the existing coarse multi-view estimate. This removed the `/act` error.

A post-fix, CPU-only local v13 replay of `bolt_to_tray`, seed 9000, ran all 1,200 steps with valid `/act` responses but still scored 0 and ended at `no_grasp`. The evaluator trace recorded no bilateral contact or pickup and maximum lift `2.10463899e-6 m`; `/act` used 3.685 s total with p95 3.5 ms. This is a single-seed debug replay, not a replacement for the Modal 24-seed comparison above. Its wall time was not captured. Summary evidence: `/home/ubuntu/perception-v1-evidence/milestone2/wrist_refine_smoke.json`.

A follow-up Modal smoke was blocked before app creation by the workspace rate limit (`Status.RESOURCE_EXHAUSTED`, `App create rate limit exceeded`). No Modal app was created. The exact post-fix policy has not been evaluated on the full 24-seed set; the no-grasp result remains unresolved, and the policy is not considered reliable. No `bolt_and_nut_to_fixture` or mock-pack evaluation was attempted.

### Oracle plumbing diagnosis and base-frame correction

The evaluator-only oracle path was exercised locally in the official v13 image. The first comparison exposed a staged-kinematics frame error: `robot_spec()` left `base_link` at z=0, while the tabletop engine places it at `rc_engine.cell.BASE_Z = 0.187 m`. At the same HOME joint state, the palm FK differed by exactly 0.187 m vertically (the wrist-camera position had the same offset); orientation and arm Jacobians matched. This was reachable in policy execution: `PerceiveExpertPolicy` loads the staged model for `SkillController` FK/IK, while its targets are engine-world positions. The mismatch explains the earlier oracle `no_grasp`; target tracking itself matched the engine target within 4.5e-7 rad, and the joint command was not speed-scaled.

`tools/build_weights.py` now writes the official `BASE_Z` into the staged MJCF and includes it in the reference FK check. A 1,000-random-q comparison against the actual reset tabletop engine model then measured palm/camera position error 0 m; maximum rotation-matrix element errors were 6.7e-16 (palm) and 4.76e-7 (camera). The policy's first seed-9000 action now differs from the privileged expert by at most 1.9e-5 rad; closure was at step 55 vs expert step 56.

The base-corrected oracle run covered seeds 9000–9002 (200-step cap). All three achieved evaluator-reported bilateral grasp and sustained pickup; max lifts were 0.1431, 0.1514, and 0.1487 m. The episodes then ended with `policy_http_error`/`protocol_error` (HTTP 500 during placement), so this is not a successful end-to-end oracle result. See `/home/ubuntu/perception-v1-evidence/milestone2/oracle_debug/base-fixed/policy-run/result.json`, `policy-run/bolt_to_tray.policy.log`, and `seed-{9000,9001,9002}-actions.jsonl`. Closure overlays and corresponding perceived/GT JSON are at `/home/ubuntu/perception-v1-evidence/milestone2/oracle_debug/base-fixed/seed-{9000,9001,9002}-closure.{png,json}`; seed 9000's overlay was visually checked.

Perception substitutions and the 24-seed post-fix evaluation remain pending: the oracle policy still errors after grasp during placement, so no ablation table or completion-rate gate is reported. No follow-on tasks were run.
