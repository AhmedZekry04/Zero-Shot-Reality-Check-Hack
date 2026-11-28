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
