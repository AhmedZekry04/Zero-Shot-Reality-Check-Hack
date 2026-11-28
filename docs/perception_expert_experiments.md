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

All Modal runs owned by this handoff completed or stopped; no Modal apps were left running.
