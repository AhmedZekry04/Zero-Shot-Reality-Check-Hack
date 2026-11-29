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

### Placement exception, perception ablations, and transport-state fix

The placement HTTP 500 was traced in `/home/ubuntu/perception-v1-evidence/milestone2/oracle_debug/traceback/seed-9000-policy-traceback.log` to `KeyError: 'hex_m30'` in `PerceivedWorld.seat_pose()` during `SkillController.place_vertical_bolt()`. The debug-only oracle seated-pose map did not contain the inferred SKU key. Seat poses now come from fixture geometry; oracle goal assignment is overridden from evaluator metadata only when the explicit debug flag is enabled. With this fix, oracle `bolt_to_tray` completed seeds 9000, 9001, and 9002 in 155, 317, and 158 steps, with scores 104.5269, 94.2048, and 104.2504, respectively.

One-at-a-time evaluator-only substitutions used seeds 9000–9005, a 240-step cap, and the same policy/executor/action-chunk path. Results by failure stage:

| Mode | Completion | Grasp | Sustained pickup | Suspected drop | Misplaced at cap |
|---|---:|---:|---:|---:|---:|
| No substitution | 0/6 | 6/6 | 6/6 | 6/6 | 0/6 |
| Fixture pose | 0/6 | 6/6 | 6/6 | 6/6 | 0/6 |
| Part xy | 0/6 | 6/6 | 6/6 | 6/6 | 0/6 |
| Part z | 0/6 | 6/6 | 6/6 | 1/6 | 5/6 |
| Bolt axis/yaw | 0/6 | 6/6 | 6/6 | 6/6 | 0/6 |
| Pose class | 0/6 | 6/6 | 6/6 | 6/6 | 0/6 |
| Goal seat assignment | 0/6 | 6/6 | 6/6 | 6/6 | 0/6 |
| Full oracle | 3/6 | 6/6 | 6/6 | 0/6 | 3/6 |

The part-z substitution is the only single estimate that substantially improved transport retention, but it did not complete placement within the cap. The full-oracle washer variants remained misplaced at the cap; the three bolt variants completed.

Closure overlays use fresh wrist-frame inference (the model keypoint circles) and GT projections (crosses); the JSON records 3D perceived-vs-GT values, the estimates used by the controller, and pixel errors:

- `/home/ubuntu/perception-v1-evidence/milestone2/oracle_debug/closure-evidence-v2/seed-9000-closure.png` and `.json`
- `/home/ubuntu/perception-v1-evidence/milestone2/oracle_debug/closure-evidence-v2/seed-9001-closure.png` and `.json`
- `/home/ubuntu/perception-v1-evidence/milestone2/oracle_debug/closure-evidence-v2/seed-9002-closure.png` and `.json`

All three overlays were visually checked. For seed 9000 at closure, the perceived part position was 13.72 mm from GT (xy errors -8.66/-10.08 mm; z +3.40 mm); the current-frame center keypoint was 2.20 px from GT. For seed 9001 the part position error was 0.82 mm and center-keypoint error 1.99 px. The nominal-side-view fixture fits were still coarse (20–39 mm xy error on these samples).

Action traces after grasp exposed the placement failure chain. The resting-height prior was being applied again while the part was held: for seed 9000 the policy estimate stayed at z=0.023 m while GT part z rose to about 0.160 m. `SkillController.place_tray()` then computed the in-hand vertical offset from palm height minus this clamped part z, corrupting the release height. This is reachable on the no-oracle path: post-lift wrist re-observations call `_part_estimates()`, whose resting-height correction previously treated a carried bolt/washer as if it were still resting on the table. The part-z oracle substitution avoided the clamp by restoring dynamic GT z at each step, matching its improved retention in the ablation.

`PerceiveExpertPolicy` now captures the perceived part-to-palm rigid transform when the gripper closes and updates the held part pose and bolt points from measured palm FK while the gripper remains closed; it clears the transform on release. The oracle mode keeps using current GT values. A no-oracle v13 smoke then completed seeds 9000 and 9001 (325/152 steps, scores 93.8452/104.8089; 2/2 completion). Seed 9000 held the part for 236/237 transport steps; seed 9001 for 58/61. Smoke evidence: `/home/ubuntu/perception-v1-evidence/milestone2/oracle_debug/carry-offset-smoke/policy-run/result.json`.

### Post-fix full-perception `bolt_to_tray` evaluation

The corrected no-oracle policy completed **22/24** runs (91.7%; mean score 90.12), with the privileged expert completing **22/24** (mean score 95.60) on the identical seeds. Both policy failures were suspected transport drops (9002 and 9106); the expert failures were seed 9102 (`misplaced`) and 9114 (`dropped`). There were no policy HTTP failures or protective stops. The completion gate was met, so the conditional `bolt_and_nut_to_fixture` and six-task mock-pack evaluations were launched.

| Seed | Policy score / success (steps) | Policy failure stage | Expert score / success (steps) | Expert failure |
|---:|---:|---|---:|---|
| 9000 | 93.85 / yes (325) | — | 104.53 / yes (155) | — |
| 9001 | 104.81 / yes (152) | — | 103.89 / yes (162) | — |
| 9002 | 0.57 / no (1200) | dropped | 104.90 / yes (151) | — |
| 9003 | 104.43 / yes (156) | — | 103.45 / yes (167) | — |
| 9100 | 96.26 / yes (275) | — | 105.29 / yes (147) | — |
| 9101 | 103.89 / yes (162) | — | 103.71 / yes (164) | — |
| 9102 | 97.34 / yes (255) | — | 4.06 / no (260) | misplaced |
| 9103 | 103.03 / yes (172) | — | 103.80 / yes (163) | — |
| 9104 | 90.11 / yes (421) | — | 97.46 / yes (253) | — |
| 9105 | 102.69 / yes (176) | — | 103.45 / yes (167) | — |
| 9106 | 3.55 / no (1200) | dropped | 105.29 / yes (147) | — |
| 9107 | 93.41 / yes (335) | — | 103.54 / yes (166) | — |
| 9108 | 92.98 / yes (345) | — | 104.62 / yes (154) | — |
| 9109 | 93.11 / yes (342) | — | 103.54 / yes (166) | — |
| 9110 | 96.36 / yes (273) | — | 105.39 / yes (146) | — |
| 9111 | 105.39 / yes (146) | — | 103.80 / yes (163) | — |
| 9112 | 96.47 / yes (271) | — | 105.39 / yes (146) | — |
| 9113 | 104.25 / yes (158) | — | 103.45 / yes (167) | — |
| 9114 | 97.29 / yes (256) | — | 4.07 / no (261) | dropped |
| 9115 | 93.58 / yes (331) | — | 103.71 / yes (164) | — |
| 9116 | 94.02 / yes (321) | — | 105.29 / yes (147) | — |
| 9117 | 104.25 / yes (158) | — | 103.54 / yes (166) | — |
| 9118 | 87.89 / yes (491) | — | 104.71 / yes (153) | — |
| 9119 | 103.37 / yes (168) | — | 103.45 / yes (167) | — |

Per-repetition policy `/act` latency and total time:

| Seed | p95 (ms) | Total (s) |
|---:|---:|---:|
| 9000 | 9.4 | 3.638 |
| 9001 | 134.3 | 2.883 |
| 9002 | 6.2 | 6.038 |
| 9003 | 88.7 | 1.826 |
| 9100 | 6.3 | 2.526 |
| 9101 | 17.4 | 2.803 |
| 9102 | 10.8 | 3.181 |
| 9103 | 151.6 | 3.621 |
| 9104 | 10.8 | 4.451 |
| 9105 | 163.6 | 3.093 |
| 9106 | 6.6 | 5.682 |
| 9107 | 8.7 | 3.723 |
| 9108 | 4.5 | 2.548 |
| 9109 | 6.9 | 2.862 |
| 9110 | 8.4 | 3.041 |
| 9111 | 88.3 | 1.873 |
| 9112 | 9.2 | 3.103 |
| 9113 | 156.0 | 3.092 |
| 9114 | 11.0 | 3.119 |
| 9115 | 8.8 | 3.566 |
| 9116 | 8.9 | 3.831 |
| 9117 | 145.7 | 2.791 |
| 9118 | 8.7 | 4.093 |
| 9119 | 13.8 | 3.928 |

Across 8,089 policy calls, cumulative `/act` time was 81.31 s; mean per-run p95 latency was 45.2 ms (maximum per-run p95 163.6 ms). Each repetition stayed within the 90 s cumulative act budget. Four local v13 workers evaluated six seeds each; the maximum worker wall time was 970.23 s, and summed worker wall time was 3,137.01 s. The expert comparison was reused from the identical-seed v13 run (27.99 s). No Modal resources or external compute charges were used for this evaluation.

Per-run result and evaluator-only diagnostic artifacts are under `/home/ubuntu/perception-v1-evidence/milestone2/oracle_debug/full-perception-24/worker-{0,1,2,3}/policy-run/result.json`, `diagnostics.jsonl`, `bolt_to_tray.policy.log`, and `engine.log`. The same-seed expert rows are in `/home/ubuntu/perception-v1-evidence/milestone2/bolt_to_tray_policy_vs_expert.json`. The diagnostic stream remained evaluator-side; no oracle fields were enabled for this full-perception run.

### Conditional evaluations

Because the full-perception `bolt_to_tray` completion rate exceeded 50%, the policy and privileged expert were also run on the same 24 seeds (9100–9119 + 9000–9003) for `bolt_and_nut_to_fixture` and all six mock-pack tasks. All seven policy runs finished using local v13 Docker workers; all expert runs finished in 245.91 s.

| Task | Policy completion / mean score | Expert completion / mean score | Policy failure stage counts | Mean episode p95 / max p95 | Policy wall |
|---|---:|---:|---|---:|---:|
| `bolt_and_nut_to_fixture` | 0/24 / 0.44 | 11/24 / 39.34 | no_grasp 24 | 11.96 / 15.30 ms | 15,989 s |
| `mock_m24_hole_decoy` | 0/24 / 0.93 | 18/24 / 64.30 | no_grasp 15; dropped 9 | 12.28 / 15.20 ms | 15,810 s |
| `mock_m36_then_m24` | 0/24 / 1.39 | 24/24 / 80.41 | no_grasp 22; protocol_error 2 | 28.08 / 373.30 ms | 14,622 s |
| `mock_washer_over_hole` | 0/24 / 3.21 | 24/24 / 99.74 | dropped 24 | 12.52 / 15.40 ms | 15,588 s |
| `mock_washer_on_standing_bolt` | 0/24 / 0.00 | 24/24 / 89.18 | no_grasp 24 | 12.52 / 15.30 ms | 15,603 s |
| `mock_bolt_on_washer` | 0/24 / 1.26 | 9/24 / 30.13 | no_grasp 24 | 12.15 / 14.30 ms | 15,838 s |
| `mock_bolt_standing_tray` | 23/24 / 86.39 | 24/24 / 90.79 | dropped 1; complete 23 | 17.58 / 20.40 ms | 5,510 s |

Across the conditional pack, the policy completed 23/168 episodes versus 134/168 for the expert. Target-level diagnostics show the failure modes more precisely: `bolt_and_nut_to_fixture` grasped and picked up 7 target-parts, then dropped all 7; `mock_m24_hole_decoy` grasped/picked up 9 and dropped all 9; `mock_m36_then_m24` had 24 target grasps, 22 pickups and 21 drops, with no placements; `mock_washer_over_hole` grasped/picked up and then dropped all 24 washers; `mock_washer_on_standing_bolt` did not grasp any washer; `mock_bolt_on_washer` grasped/picked up and then dropped the bolt in all 24 episodes; and `mock_bolt_standing_tray` placed 23 of 24 bolts. The two `mock_m36_then_m24` protocol errors occurred at seeds 9107 and 9112 after 102 and 98 steps; they were not further diagnosed. All other listed episodes ended at the 1,200-step cap.

Episodes generally used 1,200 `/act` calls; exceptions were the two early `mock_m36_then_m24` protocol errors (98/102 calls) and the completed `mock_bolt_standing_tray` episodes. Average per-run p95 is the mean of episode p95 values. The longest local policy worker wall time was 15,989 s (about 4.44 h). No Modal app was used, so no Modal charge was incurred; local host compute cost was not separately measured. The mock runs' first launch attempt omitted `--task-packs`, and the engine rejected the mock task IDs as unknown. The runner was corrected to load `/submission/infra/mock_tasks`, and all six mock tasks then finished their 24-seed evaluations.

Per-seed expert results are in `/home/ubuntu/perception-v1-evidence/milestone2/conditional/expert-results.json`. Policy `result.json`, `diagnostics.jsonl`, policy logs, and engine logs are under `/home/ubuntu/perception-v1-evidence/milestone2/conditional/<task>/policy-run/`. All conditional Docker workers exited after completion.

### Milestone 3 triage and generic fixes

Triage below refers to the pre-fix short runs (about four seeds per task where recorded). Target-level diagnostic buckets are used because an ordered task can be summarized as `no_grasp` when the first part was actually picked up and dropped before the second goal was attempted. Oracle sample counts were incomplete outside the rows where noted; these are diagnosis samples, not evaluation results.

| Task | Oracle evidence | Full-perception triage | Main gap identified |
|---|---|---|---|
| `bolt_and_nut_to_fixture` | 0/4 completed. The first bolt was grasped and lifted, then dropped before placement; the ordered nut goal was not attempted. | 0/4 completed; first-part transport/placement failures prevented the nut goal. | Placement action/pose and failure to gate release on reaching the placement target. |
| `mock_m24_hole_decoy` | Oracle result was not conclusive in the short sample. | Picked-up parts were dropped before placement in the observed traces. | Placement and placement-target reachability; not enough oracle evidence to isolate perception. |
| `mock_m36_then_m24` | Oracle short runs were incomplete; the earlier `nut_m36`-through-bolt-skill path produced a protocol error. | The second nut was once assigned to the false `nut_m20 → hex_m30` candidate; goal-view confidence filtering corrected it to `nut_m24 → hex_m24`. | Generic goal-view candidate filtering and nut-to-hex skill dispatch. |
| `mock_washer_over_hole` | 4/4 oracle samples completed. | The washer was grasped/lifted, but some traces ended without a successful placement (held at height or subsequently dropped). | Placement target and release sequencing. |
| `mock_washer_on_standing_bolt` | One successful oracle sample was recorded; broader oracle coverage was incomplete. | Short runs failed to grasp the washer. | Grasp/pose estimation and generic washer-on-bolt goal handling. |
| `mock_bolt_on_washer` | Oracle evidence was incomplete. | Bolt pickup was followed by a drop before placement in the observed traces. | Placement reachability and release sequencing. |
| `mock_bolt_standing_tray` | No new oracle triage was needed for the tray regression. | 23/24 completed in the prior full-perception evaluation. | Existing tray behavior is the regression baseline. |

The training-pack development runs on seeds 9300–9301 were also repeated after the precision changes. They did not improve completion: `train_stand_0` continued to drop its nut (while placing its bolt); `train_washer_hole_2` and `train_washer_bolt_2` dropped their carried parts; and `train_multi_nut_1` placed the first nut in one seed but dropped the other nut. The detailed per-target records are under `/home/ubuntu/perception-v1-evidence/milestone3/dev-training/` and `/home/ubuntu/perception-v1-evidence/milestone3/dev-training-postprecision/`.

Changes in this worktree:

| File | Change |
|---|---|
| `policy/perceive_expert.py` | Filter goal-view part candidates by keypoint peak confidence with fallback when none are visible; map matching-pocket nut instructions to the size-matched hex seat; reject low-confidence and spatially inconsistent wrist frames before averaging; preserve held-part pose from the measured palm transform; keep oracle/debug tracing gated by `RC_DEBUG_ORACLE`. |
| `policy/skills.py` | Route nuts through hex placement even when a seat kind estimate is imperfect; remove the short-bolt near-head override so vertical-hole bolt grasp targets the mid-shank; count hold frames only after the commanded TCP pose is reached; for tray, nut-hex, washer, and vertical-bolt placement paths, abort without releasing when the placement pose remains unreachable. |
| `infra/eval_diagnostics.py` | Keep evaluator-only per-target diagnostics and oracle metadata outside the policy input/action path. |

The two M36 protocol seeds (9107 and 9112) were re-run for 250-step smoke tests after the generic nut/seat dispatch changes. Neither reproduced the protocol exception; neither capped test established task completion.

A post-change oracle run on BNF seed 9100 verifies the placement-release guard: the bolt was grasped and lifted (max lift 0.2621 m), was retained through step 1200, and was not released, but the task did not complete and the nut was not attempted. The action trace shows why: the policy's target joint configuration produced a staged-model palm FK height of 0.0042 m while the measured palm remained at 0.1974 m, with 0.238 rad maximum target/measured joint error. The bolt remained at z≈0.284 m. Thus the guard prevents a high release/drop, but the bolt-insertion pose still needs a reachable palm-clearance solution; this is a remaining skill-planning failure, not evidence of perception success. Evidence is under `/home/ubuntu/perception-v1-evidence/milestone3/fix-smoke-bnf-hold-guard/oracle/bolt_and_nut_to_fixture/policy-run/`.

The washer path has the same measured-palm reachability check before release, but the full-perception washer-on-standing-bolt evaluation still had 22 drops and one misplaced outcome. The guard therefore did not resolve the washer failure mode by itself.

### Final full-perception measurement at cutoff

Eight local workers in the v13 image started in parallel on seeds 9000–9003 and 9100–9119. The 08:30 UTC cutoff arrived before all workers finished. Three tasks wrote complete 24-seed summaries; five were stopped after their latest completed episode. The partial tasks did not flush aggregate `result.json` files, so their score means are not reported.

| Task | Policy episodes completed | Policy mean score | Historical expert, full 24 seeds |
|---|---:|---:|---:|
| `bolt_to_tray` | 7/24 | 27.90 | 22/24; 95.60 |
| `bolt_and_nut_to_fixture` | 0/21 | — | 11/24; 39.34 |
| `mock_m24_hole_decoy` | 0/22 | — | 18/24; 64.30 |
| `mock_m36_then_m24` | 0/24 | 3.63 | 24/24; 80.41 |
| `mock_washer_over_hole` | 0/23 | — | 24/24; 99.74 |
| `mock_washer_on_standing_bolt` | 1/24 | 3.98 | 24/24; 89.18 |
| `mock_bolt_on_washer` | 0/21 | — | 9/24; 30.13 |
| `mock_bolt_standing_tray` | 1/23 | — | 24/24; 90.79 |

The expert figures are the existing historical comparator, not a rerun against the latest shared-skill edits. Policy full-task summaries:

| Task | Failure buckets (24 episodes) |
|---|---|
| `bolt_to_tray` | 9 misplaced, 5 no grasp, 3 dropped, 7 completed |
| `mock_m36_then_m24` | 16 dropped, 6 protocol errors, 1 no pickup, 1 misplaced |
| `mock_washer_on_standing_bolt` | 22 dropped, 1 misplaced, 1 completed |

The two earlier M36 smoke seeds 9107 and 9112 no longer reported protocol errors in this full run (both were classified as dropped). However, six other M36 seeds (9100, 9101, 9103–9106) did report protocol errors. Their traceback was not isolated before cutoff; the policy log shows successful HTTP responses and does not identify the underlying protocol exception.

Complete summaries and per-seed evidence are under `/home/ubuntu/perception-v1-evidence/milestone3/final-v2-hold-guard/perception/`. The BNF, M24, washer-over-hole, bolt-on-washer, and standing-tray workers were stopped before producing their aggregate summaries; the per-step evaluator diagnostics and policy logs remain in their task directories. The three completed worker wall times were 17,084.8 s (`bolt_to_tray`), 16,832.4 s (`mock_m36_then_m24`), and 18,938.3 s (`mock_washer_on_standing_bolt`). This was local CPU work; no Modal app or charge was involved.

The workers remained active and continued emitting completed-seed results until the cutoff; no individual run was identified as hung for more than 30 minutes and no rate limit occurred. Five remaining Docker workers were stopped at 08:35 UTC after the 08:30 cutoff (five minutes late while collecting the latest outputs); no v13 evaluation containers remain running. The partial result rows above are therefore explicitly incomplete and must not be treated as final 24-seed measurements.

## Branch status

The milestone 3 code changes described above are on `devin/1795875799-perception-expert-m3-wip` and are not part of this branch. They regressed `bolt_to_tray` from 22/24 to 7/24, so the release candidate on this branch uses the milestone 2 policy.

## Release candidate

This branch remains on the milestone 2 policy. `manifest.perceive_expert.json` is schema v3 and names `policy.perceive_expert:PerceiveExpertPolicy`; the tracked `manifest.json` remains unchanged. For submission, copy the alternate manifest over `manifest.json` as described in `infra/README.md`. The test submission snapshot used that manifest without modifying the tracked default.

`weights_stage/` was rebuilt with `tools/build_weights.py`; it is 59 MiB and includes a private model card, the FK-only kinematics MJCF and its meshes, and the perception checkpoint plus camera, fixture, fastener, and part geometry. The model card describes the folder contents and private status.

The v13 judged-image self-test ran against the submission snapshot and the mounted `weights_stage` (`--weights /weights`):

```text
16 passed · 0 skipped · 0 notes
ALL PASS
```

The network-isolated v13 check ran the engine and policy in one `--network none` container, connected only over loopback. `bolt_to_tray` seed 9000 completed successfully in 325 steps (score 93.8452); cumulative `/act` time was 2.429 s of the 90 s budget (p95 4.2 ms).

The release-candidate regressions used the same seeds, 9100–9119 and 9000–9003, with one local v13 worker per task:

### `bolt_to_tray`

| Measure | Release candidate | Milestone 2 policy baseline | Historical expert |
|---|---:|---:|---:|
| Completion | 22/24 | 22/24 | 22/24 |
| Mean score | 90.1558 | 90.1208 | 95.5976 |
| Failure buckets | 9104, 9106: dropped at step limit | — | 9102 misplaced; 9114 dropped |
| Maximum cumulative `/act` per repetition | 5.072 s / 90 s | — | — |
| Total `/act` / calls | 63.418 s / 8,203 | — | — |

### `mock_bolt_standing_tray`

| Measure | Release candidate | Milestone 2 policy baseline | Historical expert |
|---|---:|---:|---:|
| Completion | 24/24 | 23/24 | 24/24 |
| Mean score | 88.8611 | 86.39 | 90.79 |
| Failure buckets | None | One incomplete episode | None |
| Maximum cumulative `/act` per repetition | 3.162 s / 90 s | — | — |
| Total `/act` / calls | 65.182 s / 8,200 | — | — |

Per-seed results and evaluator diagnostics are preserved in `/home/ubuntu/perception-v1-evidence/milestone4-release-candidate/regressions/{btt,standing}/result.json`; policy and engine logs are alongside them. Neither regression exceeded the 90 s `/act` budget.

The judged inference path now builds the non-pretrained ResNet-18 backbone locally rather than importing `torchvision` when loading the policy. This avoids the Triton import chain observed in the earlier runtime startup crash; checkpoint loading was strict, and the v13 heatmap output matched a `torchvision` reference exactly (maximum absolute difference 0.0).

Known limitations: fixture-seat tasks (hex pocket, hole insertion, washers) are not yet solved by this policy. The mock pack is only 1/6 tasks, so this release-candidate regression is not evidence of hidden-task coverage.
