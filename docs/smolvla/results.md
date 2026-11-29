# SmolVLA — Team Zero-Shot

**Recommended private candidate: candidate-v3 (training seed 2028).** The [enforced tie-break](#candidate-v2-versus-v3-enforced-tie-break) favored v3 on stops, and no [final-round challenger](#final-improvement-screen) passed the gate. See the [submission handoff](#submission-handoff-team-approval-required). Keep candidate-v2 as a fallback. Neither policy completed a benchmark repetition.

## Baseline protocol

- Branch: `devin/1795877809-smolvla` (PR base: `dev`).
- Reference: authoritative contestant pack `a4979fcf6edbb147c6e76ac9f7c1f22112e00589` (v13), and team harness commit `46885d9`. The reference worktree is read-only input; neither privileged code nor benchmark fixtures are part of the submission policy.
- Training source: all **90 real episodes / 22,410 frames** in `w3joe/reality-check-dataset` LeRobot v3.0 at `39a058fa0a71ab0ae60dbdc14a83bab9e4964551`, 20 Hz. The local copy, current `v3.0` tag, and `main` resolve to this revision; the pack describes a 93-episode MIT dataset, but this downloadable v3.0 has 90 episodes and no Hub license field. No synthetic or benchmark episodes enter this baseline.
- Arm labels are **achieved-motion proxies**, not recorded commands: subtract consecutive same-episode measured joint positions, clip to ±0.05 rad, and preserve the recorded gripper target. The audit found zero difference between the source arm labels and the next measured positions on nonterminal rows, **310 clipped frames / 314 clipped joint values**, max raw delta **0.08118 rad**, and **90 terminal zero-delta holds**.
- Model: pretrained `lerobot/smolvla_base@5e8d12a`, 7-D features, fresh state/action statistics, 16-step horizon and eight-step execution prefix. BF16, frozen vision/expert-only, seed 2026, batch 8, LR 1e-4, up to 3,500 updates or 90 minutes on A100. The original 640×360 wrist/left/right videos and task strings are preserved; the model pads/resizes to 256×256. No goals are available in the real dataset or used in this baseline.
- Evaluation: public tasks and six mock tasks, seeds 9000–9003, official engine v2 points, 1,200 steps and 90 s act-request budget. Estimate = 25% public mean + 75% mock mean; this is **not** an actual hidden leaderboard score. Shorter evaluations are plumbing checks.

## Runs

| Run | Training | Full public score | Full mock score | Weighted mock proxy | Status |
|---|---|---:|---:|---:|---|
| Base example | Unadapted; six outputs, closed gripper | — | — | — | Attached-pack diagnostic: protective stop on step 1 |
| Synthetic plumbing smoke | 200 updates on 8 episodes | — | — | — | Attached starter `ALL PASS`; not the comparison baseline |
| Preliminary real-data UR12e baseline | All 90 episodes, achieved-motion proxies | 0.000 | 0.000 | 0.000 | 0/32 completed |
| Exact-command synthetic comparison | 43 successful episodes / 19,358 frames | 0.000 | 0.207 | 0.155 | 0/32 completed |

Both 3,500-update runs used the same model and optimizer recipe; real data used two video-loader workers and synthetic four. The [real run](https://modal.com/apps/zeroshot/main/ap-W5dOSud4rrFfoCKSpwRsSI) took **550.6 s** on A100 40 GB (2,233 MiB peak PyTorch GPU allocation, $0.4717 estimated Modal training compute / $0.3210 GPU-only). The [synthetic run](https://modal.com/apps/zeroshot/main/ap-jNgN7v3boJCXoJT0KYUQen) took **355.8 s** on A100 80 GB (2,217.8 MiB, $0.3588 / $0.2469). The first synthetic allocation was preempted before any logged update; these costs are for the completed training jobs. The real/synthetic mean losses over the last 25 updates were 0.442/0.353 respectively; they are not directly comparable across training targets and normalization statistics.

The two BF16 jobs overlapped on separate A100s rather than waiting for H100; both completed before the H100-first update. Measured training-loop throughput was **51.9 real / 80.8 synthetic sampled windows per second** (28,000 windows divided by each loop duration). Both loaders use pinned memory and persistent workers; the synthetic clips are smaller, so the throughput difference is not a controlled GPU comparison. GPU utilization percentage and whole-device peak training VRAM were not sampled. No checkpoint was retrained solely to change hardware.

Both checkpoints passed the attached starter self-test (`10 passed · 0 skipped · 0 notes`, `ALL PASS`). The initial full synthetic dispatch hit a scratch-directory collision when Modal reused a worker for another task. Evaluation was restarted from the same checkpoints with per-invocation scratch directories; no retraining or policy changes were made.

### Preliminary real-data evaluation

[Official runner results](https://modal.com/apps/zeroshot/main/ap-dYyMGsMaOr8uz4N2uBfzu0), on A10. All rows use seeds 9000–9003. Time is 20 Hz; stop counts are included in the mean steps. Latencies are mean/p50/p95, and VRAM is the sampled sandbox peak (engine plus policy), not the judged combined CPU/GPU peak. No repetition completed, so finish precision is not applicable.

| Task | Points | Completed | Finish precision | Mean steps | Step cap / protective stops | /act (ms) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| bolt_to_tray | 0.000 | 0/4 | — | 988.75 | 3 / 1 | 244.8/241.5/261.0 | 2228 |
| bolt_and_nut_to_fixture | 0.000 | 0/4 | — | 1200 | 4 / 0 | 248.8/244.8/265.9 | 1982 |
| mock_bolt_on_washer | 0.000 | 0/4 | — | 1200 | 4 / 0 | 248.3/249.0/261.3 | 1982 |
| mock_bolt_standing_tray | 0.000 | 0/4 | — | 1200 | 4 / 0 | 259.3/257.6/273.0 | 1983 |
| mock_m24_hole_decoy | 0.000 | 0/4 | — | 1200 | 4 / 0 | 246.1/246.2/253.5 | 1982 |
| mock_m36_then_m24 | 0.000 | 0/4 | — | 1200 | 4 / 0 | 262.0/262.9/279.6 | 1983 |
| mock_washer_on_standing_bolt | 0.000 | 0/4 | — | 1200 | 4 / 0 | 247.5/250.8/257.6 | 1982 |
| mock_washer_over_hole | 0.000 | 0/4 | — | 1200 | 4 / 0 | 244.8/244.6/252.2 | 1982 |

Overall latency was **250.3/249.6/269.5 ms** across 4,695 calls. The only protective stop was the **front safety plane** (`plane:front`, public tray seed 9003, step 355, reported boundary value 0.95 m). There were no runner-reported action clamps and no final or peak sampled placement progress. Policy RSS was unavailable.

### Exact-command synthetic evaluation

[Official runner results](https://modal.com/apps/zeroshot/main/ap-xg8uYZjkpjfSlAQMNiWmoT). All rows use seeds 9000–9003. Time is 20 Hz; stop counts are included in the mean steps. Latencies are mean/p50/p95 in ms, and VRAM is the sampled sandbox peak (engine plus policy), not the judged combined CPU/GPU peak. `—` is not a success-quality result; no repetition completed.

| Task | Points | Completed | Finish precision | Mean steps | Step cap / protective stops | /act (ms) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| bolt_to_tray | 0.000 | 0/4 | — | 1061 | 3 / 1 | 249.1/251.2/259.6 | 2228 |
| bolt_and_nut_to_fixture | 0.000 | 0/4 | — | 1184.50 | 2 / 2 | 246.5/243.3/259.5 | 1981 |
| mock_bolt_on_washer | 0.274 | 0/4 | — | 1029.50 | 3 / 1 | 245.3/244.5/253.9 | 1980 |
| mock_bolt_standing_tray | 0.000 | 0/4 | — | 1200 | 4 / 0 | 246.6/242.8/259.8 | 1981 |
| mock_m24_hole_decoy | 0.000 | 0/4 | — | 827.25 | 2 / 2 | 250.6/253.5/261.4 | 1980 |
| mock_m36_then_m24 | 0.970 | 0/4 | — | 540.50 | 0 / 4 | 313.5/312.0/325.9 | 2006 |
| mock_washer_on_standing_bolt | 0.000 | 0/4 | — | 1124 | 2 / 2 | 313.4/312.6/328.3 | 2006 |
| mock_washer_over_hole | 0.000 | 0/4 | — | 878.25 | 2 / 2 | 252.9/252.8/258.5 | 1981 |

Overall latency was **262.1/252.7/316.9 ms** across 3,927 calls on A10/A10G. The 14 protective stops were **13 flange-speed (`speed:tcp`)** and **1 right safety plane (`plane:right`)**; the runner reported no action clamps. Three mock repetitions earned partial placement credit (`mock_m36_then_m24` seeds 9001/9003 and `mock_bolt_on_washer` seed 9001); final engine doneness was 0.459, 0.447, and 0.256 respectively. All three ended in flange-speed stops. The official runner emitted 0.0 quality for uncompleted runs; no finish precision or stable-pickup rate can be estimated. Policy RSS was unavailable.

The earlier synthetic collection provided 12 successful episodes / 5,544 frames for a smoke and a separate 43-episode / 19,358-frame set. Neither is used in the real baseline. Follow-up collection and broader synthetic conversion were stopped when the team switched strategy; no hyperparameter sweep was launched. The first GPU smoke failed on the vision connector because its 224-pixel input gave a 14×14 patch grid incompatible with a shuffle factor of four. Changing only the model input to 256 resolved that failure on the explicit A100 retry: 200 updates in 68.37 s end to end, 2,217.8 MiB peak PyTorch GPU allocation, estimated $0.0399 GPU-only. It reached the attached starter's `ALL PASS` and ran 120 steps on `bolt_to_tray` seed 9000 without a protective stop: 0.0 points, 252.9/255.4/268.9 ms mean/p50/p95, 1,977 MiB sandbox VRAM peak on A10. [Synthetic smoke](https://modal.com/apps/zeroshot/main/ap-F94X8JddhjnmADiGEfLvO7).

### Flange-speed follow-up (no retraining)

The baseline's 14 mm cap limits **one commanded target to the next**, not the live flange. The official `/step info.protective_stop.value` was 0.609–0.839 m/s across the 13 speed stops; for example, `mock_m36_then_m24` seed 9000 stopped at step 595 at 0.699 m/s. The attached engine advances an internal servo command toward its persistent target, adds joint-velocity feedforward, and checks live `tool0` speed every physics substep. The policy used a 40% catch-up assumption for unobserved steps within a chunk, which can understate tracking error.

A [traced rerun with the original adapter](https://modal.com/apps/zeroshot/main/ap-qfO7CAKre6C49MvYnGHeY6) reproduced the failure mode on `bolt_to_tray` seed 9000. At step 709, target and measured flange positions were **81.6 mm apart**, while the realized speed peak was only **0.018 m/s**. At step 718, the pre-step gap had shrunk to **55.6 mm**, and the commanded target moved only **2.92 mm**. Yet measured J5 moved from **1.835 to 1.642 rad** in that step, toward its pre-step target (**1.638 rad**). The engine reported `speed:tcp` at **0.647 m/s**, and the observer recorded a **0.662 m/s** substep peak. This was action **6 of 8**, inferred from the 90 policy calls, fixed eight-action prefix and no runner holds, not a fresh chunk boundary. This confirms catch-up in the traced repetition, but does not identify what caused the initial lag or establish the same mechanism for the other stops. Fresh engine episode IDs affect policy sampling, so the rerun did not reproduce the original seed's exact trajectory. FK differed from engine `tool0` by at most `3.43e-11 m` throughout the traced rollout; an independent 51-configuration check found position/speed errors up to `3.43e-11 m` and `2.07e-10 m/s`.

The feedback adapter no longer assumes catch-up inside a chunk. It uses the latest measured joints throughout, caps target-to-target flange displacement at 9 mm, and checks the estimated feedforward-adjusted target against an 18 mm flange gap and joint-gap limits. If already outside the gap envelope, it tries to retract toward the measurement while preserving the command-side joint and box checks. These are conservative command limits, not a proof that realized speed stays under 0.5 m/s. In a local 480-step scripted engine test (not a played checkpoint), peak speed was 0.2684 m/s before and 0.0917 m/s after, with no stops in either case.

| Checkpoint / adapter | Public mean | Mock mean | Weighted estimate | Completions | Protective stops | /act mean/p50/p95 (ms) | Peak GPU (MiB) |
|---|---:|---:|---:|---:|---|---|---:|
| Synthetic / baseline | 0.000 | 0.207 | 0.155 | 0/32 | 13 speed, 1 right plane | 262.1/252.7/316.9 | 2228 |
| Synthetic / feedback | 0.249 | 0.160 | 0.182 | 0/32 | 0 | 248.3/247.5/262.5 | 2227 |
| Real / baseline | 0.000 | 0.000 | 0.000 | 0/32 | 1 front plane | 250.3/249.6/269.5 | 2228 |
| Real / feedback | 0.000 | 0.000 | 0.000 | 0/32 | 0 | 244.2/243.2/259.3 | 2229 |

Both unchanged checkpoints with the feedback adapter passed the attached self-test (`10 passed · 0 skipped · 0 notes`, `ALL PASS`). In the [full synthetic feedback rescore](https://modal.com/apps/zeroshot/main/ap-xjC2Xs4s1hoJSUHKRA097q) on A10, all 32 repetitions reached the 1,200-step limit without a runner-reported clamp or protective stop. Peak measured flange speed across engine substeps was **0.163 m/s**, below the 0.5 m/s target in all 32 repetitions, not a guarantee beyond these trials. The official per-task scores were **0.497** for `bolt_and_nut_to_fixture` and **0.958** for `mock_m36_then_m24`, and zero for all six other tasks. Three repetitions received partial credit; none finished, so finish precision is not applicable. The estimate rose from 0.155 to 0.182 despite lower mock points. Hardware mix and random policy samples differ between evaluations; this is not a paired trajectory or latency comparison. Eval spend was not measured.

In the [full real feedback rescore](https://modal.com/apps/zeroshot/main/ap-4HKCMJtyOXWDIRrFDbkZLn) on A10, all 32 repetitions reached the 1,200-step limit without a runner-reported clamp or protective stop. Peak measured flange speed was **0.123 m/s**. All eight per-task means remained zero.

The ranking by estimated weighted proxy is synthetic with feedback, synthetic baseline, then both preliminary real versions (tied). The synthetic checkpoint with feedback is the first candidate for further validation, not a release candidate.

## Pack 60b22ac and next dataset readiness

**No benchmark scores need recalculation.** The extracted `60b22acaa2deda6b93b18d8af04e178f62a7c561` pack differs from `a4979fc` in `PUBLISHED_FROM`, `contestants/RULES.md`, and `docs/api.md` only. The engine (including `score.py` and `tasks/tabletop.py`), runner (including `scoring.py`), safety limits, runtime, and starter are byte-identical. The new rules let organizers rerun **submitted** policies with the same pinned code, model and settings; the current-simulator result replaces the old leaderboard score without a new submission, charge, or cooldown. They do not change the scoring formula or weights. An independent aggregation of the 128 saved repetitions reproduced all four public, mock and weighted estimates above. These remain local official-engine benchmark scores, not submission or hidden leaderboard results. The public Hub dataset's `v3.0` and `main` still resolve to `39a058fa` with **90 episodes / 22,410 frames at 20 Hz**; the pack's 93-episode description is not reflected in that revision.

**Retraining is blocked on an exact-submitted-command export.**

| Team artifact inspected | Finding |
|---|---|
| `RL-ground-zero@cc6c045`, `zeroshot-lerobot-demos:/zip-a4979fc-h100-shared-baseline/` | The sharded/salvaged run exists, but the LeRobot writer stores the clean servo-projected next **absolute** joint pose; the actual submitted delta is passed to the callback and not saved. The sampled shard's engine fingerprint matched both packs and its receipt had zero protective stops. All 426 rows in its two saved episodes exceeded ±0.05 rad on at least one action joint, ruling out submitted-delta labels. |
| `zeroshot-eval-artifacts:/recorder-v2/a4979fc-recorder-v2-pilot-r2` | Manifest reports 157 retained stop-free episodes / 64,349 retained frames. Recorder v2 stores clean guarded deltas, **not the noisy commands actually submitted**; its idle-frame gaps also require explicit chunk-boundary handling before 16-step training. |
| `zeroshot-eval-artifacts:/v13-transit-dart-r3-full1000/dataset.json` | The manifest lists 1,035 episodes and includes all six mock benchmark task definitions. It is not eligible for a clean comparison on this suite. |

The producer handoff needed is a pinned manifest and read-only dataset URI for a stop-free export, with the 7-D action equal to the submitted target-relative arm increment plus absolute gripper target. Keep any clean intent, engine-applied target change and measured motion separate. Include original step indices and excluded task/seed coverage; verify a few retained episodes against the submitted command stream before conversion. Do not synthesize commands from absolute labels or fill idle gaps as if they were contiguous actions.

Once validated and GPU capacity is approved, compare one run using the original synthetic recipe: same pretrained revision, fresh dataset statistics, frozen vision/expert-only BF16, 3,500 updates, batch 8, LR `1e-4`, seed 2026, 16-step training horizon and the existing feedback adapter with prefix 8. The previous training run took **0.099 A100-80GB GPU-hours**; treat that as a reference, not a budget guarantee for a different data layout. Use new data and checkpoint tags, retain the original artifacts, and run the same eight tasks and seeds before tuning. No generation, training or evaluation job was launched for this audit.

**Pickup is not backfillable from the saved reports.** The official scorer reports placement and completion; `doneness` measures progress toward a placement target, not whether an object was grasped or lifted. The baseline runner did not log per-step object pose or grasp events, and sparse images of two historical episodes cannot establish failure to pick up. Historical pickup remains **not measured**, not zero.

Future eval/rescore runs attach [shared manipulation diagnostics v1](../eval/diagnostic_metrics.md) to each repetition: bilateral contact, sustained pickup (2 cm for five consecutive 20 Hz steps), maximum lift, transport retention, final placement, official completion, and failure/stop stage. The engine-side observer does not write to the policy payload or change official points. No baseline scores or checkpoints were replaced.

`RL-ground-zero@03c624c` now writes parallel recorder-v2 shards with original step indices and chunk starts, but its recorder still receives the clean `nominal` delta while the engine receives `exe`. The dataset card does not identify a published new production dataset. The handoff remains blocked: require a pinned artifact and matching submitted stream, a compatible pack and successful stop-free provenance, a verified contiguous 20 Hz sequence within each training window, and a seed/task manifest excluding the benchmark. No GPU run was launched.

## Absolute joint-position alternative (CPU replay only)

**Data checked.** The locally retained LeRobot shard is from `zeroshot-lerobot-demos:/zip-a4979fc-h100-shared-baseline/shards/train_m36n_hex_m36-40000-40090/` in workspace `zeroshot` (generation `2069ce5`, expert `7aa79b8`, pack `a4979fc`; the receipt's `79d453b2…` safety/tabletop digest matches both checked packs). It contains **2 successful, stop-free episodes / 426 consecutive 20 Hz frames** with seeds 40000–40001. The inspected task is a standalone M36 nut placement, not the held-out ordered M36-then-M24 composition or another mock definition. This verifies separation **for the sample only**. A live volume listing failed with `Error: Token missing. Could not authenticate client.` Neither the latest available shared artifact nor its total eligible episodes were verified. The older producer report's ~610 successes were an in-flight count, not a validated published dataset size.

**What the labels mean.** The six arm values are the absolute **next joint positions simulated under the clean, guarded command from the live pre-action state**, not the clean commanded target, the noisy applied target, or the observed next state under the noisy command. The seventh value is the absolute gripper command. Across the two episodes the stored labels differed from the next recorded measurement by up to **0.00615 rad**. Replaying the pinned producer reproduced both episode lengths and their successful placement (`doneness=1`), with scores within 0.00003 points of the receipts. The stored arm labels matched the replayed clean servo projections within **0.000020 rad** and differed from the replayed applied targets by up to **0.05663 rad**.

**Adapter check.** The separate `AbsoluteUR12eSmolVLA` adapter subtracts the persistent commanded target (not measured joints), clips each request to ±0.05 rad, and sends it through the same feedback guard as the delta checkpoint. It advances the target only for acknowledged chunk elements. CPU replay used every recorded label in order, official `a4979fc` scoring and protection, and prefix 8. Reproduce with `python -m smolvla.replay_absolute SHARD_PARQUET SHARD_RECEIPT TRAINING_TASKS_JSON WIDE_PROFILE_JSON` in v13 with the attached engine and the pinned producer's `tools/training_sim.py` on `PYTHONPATH`.

| Seed | Expert points / doneness | Absolute replay points / doneness | Joint RMSE vs label | Max joint error | Protective stop |
|---|---:|---:|---:|---:|---|
| 40000 | 99.874 / 1.000 | 0.000 / 0.000 | 0.382 rad | 0.878 rad | None |
| 40001 | 92.872 / 1.000 | 0.000 / 0.000 | 0.385 rad | 0.878 rad | None |

The policy's persistent target matched the engine target within `4.45e-16 rad` at request boundaries. Refreshing measured feedback every step (prefix 1, diagnostic only) still gave zero doneness and 0.365–0.370 rad RMSE. Neither test reproduces the expert's placement, and the error is not explained by target bookkeeping or the prefix alone. A measured pose includes servo lag, gains, feedforward and contact response. Treating it as the new target does not invert that dynamics: it discards the lead the expert supplied, can add another layer of tracking lag under the safety limits, and plays gripper events on the original schedule even if the arm falls behind. This is a negative result for direct replay of these labels, not proof that all absolute-position models fail.

**Training and scoring status.** No absolute-position checkpoint, GPU job, or shared benchmark run exists. The feedback delta checkpoint remains at an estimated **0.182**; there is no comparable absolute-position score. Before spending one training run, verify a live read-only artifact and a complete task/seed manifest, then repeat replay on a representative subset with the same safety controller. If viable, retain the original recipe (3,500 steps, batch 8, LR `1e-4`, BF16, seed 2026, horizon 16, prefix 8) under new paths and run the same eight tasks × seeds 9000–9003 with official scoring and diagnostics. A comparison trained on a different dataset would test the whole alternative, not isolate action representation.

### Follow-up: shared data verified; absolute targets did not pass the replay gate

- **Newest multitask absolute-action dataset found in the read-only inventory:** `zeroshot-lerobot-demos:/zip-a4979fc-h100-shared-baseline/salvaged/merged-fast`. Its episode table had modification time **2026-11-28 17:06:33 UTC** and SHA-256 `62d62ef96bfd6c4afc4e40527a587ff286ec5dd230f2a1a93b162255ddc10739`. It contains **864 unique episode rows, 268,508 frames, 22 task variants** at 20 Hz. These are episode-table counts, not `meta/info.json` counts, which are incorrectly zero. The parent run has 506 source shard directories, 23 task variants, and allocated seeds in **[40000, 42000)**, disjoint from 9000–9003. Its sampled source receipts pin `a4979fc` physics (engine digest `79d453b2…`, also matching `60b22ac`), producer `2069ce5` and expert `7aa79b8`. There is no per-episode seed field in the merged table; the replay sample was joined back to source receipts by prompt, frame count, and the exact action/state extrema. All ten had unique matches and contiguous frame indices.
- **Benchmark separation:** the complete merged artifact is not ready to train as-is. Exclude `train_m33w_bore_m16` and `train_washer_on_bolt` because they share the held-out target/goal composition, and conservatively exclude `train_m16b_tray` due to its overlap with the M16 standing-tray mock. The episode table has 40 / 0 / 40 rows from those variants, respectively, leaving **784 candidate rows across 20 variants** before full receipt and video validation. The five replay tasks below have distinct compositions. The newer perception output inspected was scene imagery with no physics rollout; Recorder v2 R2 has guarded delta labels. The contemporaneous `zeroshot-action-representation:/tray-a4979-pilot-v1-cpu/paired` snapshot had **63 NPZ episodes** for public `bolt_to_tray`, file seeds between 50004 and 50075, newest observed file **17:06:05 UTC**. It is a separate single-task action audit, not the multitask LeRobot export.
- **Action semantics confirmed:** regenerating the pinned producer trajectories reproduced **10/10** expert completions and recorded lengths (maximum score discrepancy **0.090** points). Stored arm labels matched the clean scratch servo's measured output within **0.000331 rad**, vs up to **0.015203 rad** from the next recorded noisy measurement, **0.096893 rad** from the intended clean target (prior target plus clean delta), and **0.093193 rad** from the live applied target. In the separate tray audit, the four sampled NPZs expose these representations independently: `acts[:6]` equals the clean guarded delta, while `clean_next_q` is absolute and agrees with live measured output to `1e-14 rad` on the **273** samples where clean and submitted commands are identical.

The `a4979fc` CPU replays used the original prefix 8, feedback guard and engine safety/score, with no extra settling actions. **Lookahead +2** (100 ms) takes only the arm labels from two frames later, holds the final arm label at the end, and leaves the gripper on the original schedule. RMSE below is the mean of per-episode RMSE against the original, unshifted absolute arm labels.

| CPU replay | Expert placements reproduced | Mean official points | Mean final doneness | Protective stops | Mean joint RMSE |
|---|---:|---:|---:|---:|---:|
| Multitask: plain absolute targets | 0/10 | 0.000 | 0.000 | 0/10 | 0.616 rad |
| Multitask: +2-step lookahead | 0/10 | 0.000 | 0.000 | 0/10 | 0.621 rad |
| Supplemental tray: plain `clean_next_q` | 0/4 | 0.000 | 0.000 | 0/4 | 0.388 rad |
| Supplemental tray: +2-step lookahead | 0/4 | 0.000 | 0.000 | 0/4 | 0.391 rad |

| Multitask source variant | Seeds in order | Expert points | Plain RMSE (rad) | +2 RMSE (rad) |
|---|---|---|---|---|
| `train_m16b_bore_m16` | 40000, 40001 | 94.904, 86.124 | 1.1255, 1.0436 | 1.1338, 1.0489 |
| `train_m24n_tray` | 40000, 40001 | 103.890, 103.625 | 0.4230, 0.4285 | 0.4305, 0.4353 |
| `train_m33w_bore_m24` | 40000, 40001 | 70.387, 78.110 | 0.3979, 0.4024 | 0.4001, 0.4049 |
| `train_m36n_hex_m36` | 40000, 40001 | 99.874, 92.872 | 0.3817, 0.3845 | 0.3896, 0.3904 |
| `train_small_bolt_then_nut` | 40001, 40007 | 72.567, 72.273 | 0.9258, 0.6494 | 0.9277, 0.6494 |

Run the earlier replay command with `--lookahead 2` for the compensated variant, or without the flag for plain targets. The same zero-doneness result on five variants rules out the original two-episode sample as the only failure case. The lookahead result does not rule out absolute **controller-target** supervision or a more accurate servo inverse. **Neither variant reproduced most expert placements, so no training, GPU job or shared-benchmark comparison was run.** The delta feedback estimate remains **0.182**; the zeroes here are CPU oracle-replay results, not a benchmark score for an absolute-position model.

### When the final dataset arrives

RL-ground-zero is still developing the final export. The datasets above are intermediate snapshots, **not training inputs for this run**. Do not regenerate data or start training or evaluation until the team confirms the final export is ready.

Ask the producer for a **read-only Modal URI** (`volume-name:/path/to/export`) or a **full-commit HF dataset URI** (`hf://owner/repo@<40-hex-commit>`), plus the approved SHA-256 of its `smolvla-manifest.json` from the handoff. The current intake contract is a producer-supplied **LeRobot v3.0 export**, not a format converter. Confirm the producer's format before launch; do not derive new labels or fill in missing provenance on their behalf.

- Keep the canonical `meta/`, `data/` and `videos/` tree with correct episode and frame counts, stats, and clip locators. Training expects 20 Hz, seven float32 values each for `observation.state` and `action`, and three RGB 224×224 live MP4 streams in `observation.images.camera1` (wrist), `camera2` (left), and `camera3` (right). The corresponding `goal_camera1`–`goal_camera3` streams are optional as a set; the existing recipe does not train on them.
- The manifest pins `schema_version: 1`, `dataset_uri`, full `contestant_pack` SHA (`a4979fc` or its engine-equivalent `60b22ac`), and `joint_order: ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]`. Its `files` object maps every path under the three canonical directories to its SHA-256. Its `tasks` object maps each source task ID to its producer task definition (including `task_id`, `instructions`, `parts`, and `goals` in contestant-pack format).
- Add independent per-frame audit columns to each data Parquet shard and declare them in `meta/info.json` features: `source_task` (string, shape `[1]`), `seed` and `source_step` (int64, `[1]`), and, for delta mode, `submitted_action` (float32, `[7]`). The manifest can override the column names via `"fields": {"task": "...", "seed": "...", "step": "...", "submitted": "..."}`. Do not alias the submitted field to `action`. Source steps and canonical frame indices start at zero within each episode; canonical timestamps are elapsed seconds. The validator compares source definitions with the pinned mock suite by ID and part/goal composition, ignoring part aliases and spawn coordinates.
- For the planned exact-command run, set `action_semantics: "submitted_target_relative_delta"` and use `--action-mode delta`. The validator checks all rows against the independently recorded seven-value command, including the gripper. `--action-mode abs` is reserved for explicitly declared `"absolute_controller_target"` labels, **not** measured or servo-projected positions. Delta mode uses the existing feedback controller; abs mode packages the absolute-to-delta feedback adapter.

After confirmation, run the single entry point below **first without** `--dataset-ready` for a CPU-only preflight. It prints JSON with the URI, manifest hash, pack, mode, counts and validation result, and fails without requesting a GPU on invalid input. No training or evaluation is started by the preflight.

```sh
modal run smolvla/modal_run.py::train_final \
  --dataset-uri '<confirmed-dataset-uri>' --manifest-sha256 '<approved-sha256>' \
  --action-mode delta
```

Only after confirmation and a successful preflight, re-run the same command with `--dataset-ready --tag <new-run-tag>`. The entry point revalidates the bytes on CPU before it stages a private copy and requests a GPU; it refuses existing output paths. It logs provenance and saves results under `smolvla-ur12e-models-1795877809:/final-<new-run-tag>-delta-<hash-prefix>/`, without touching earlier checkpoints. It uses the existing staged base, H100 with A100 fallback, 3,500 steps (5,400 s cap), batch 8, LR `1e-4`, BF16, seed 2026 and horizon 16. It does not launch evaluation automatically.

### Attached-pack unadapted diagnostic

`bolt_to_tray`, seed 9000, capped at 120 steps: **0.00 official points**, no completion, precision 0, `protective_stop` on step 1, no protocol failure. The only measured /act call took **311.4 ms** (not a stable latency estimate). NVIDIA A10G sandbox peak, including the engine, was **1,672 MiB**. [Modal run](https://modal.com/apps/zeroshot/main/ap-nzZxVa241ALL0wxpP1ybQZ). This is one diagnostic repetition, not a full public score.

### Pre-attachment unadapted diagnostic

`bolt_to_tray`, seed 9000, capped at 120 steps (6 s simulated): **0.00 points**, no completion, precision 0, no protocol failure. On NVIDIA A10, /act mean/p50/p95 were **22.4 / 16.4 / 18.4 ms**, and sandbox peak VRAM (including engine) was **1,646 MiB**. The runner reported 106 elbow-limit clamps and shoulder/wrist clamps. This used the superseded engine and is not comparable to attached-pack runs. The example's weights and processors were pointed at local VLM assets without changing its action translation or state. [Modal run](https://modal.com/apps/zeroshot/main/ap-VHijtK2Dy83qml8Qe8M3Mu).

### Attached-pack compliance

- **Engine and scoring:** the attachment was extracted and verified. Local Docker image `rc-engine:a4979fc`; Modal loads the attached engine, runner, and checks into the pinned v13 runtime. Scoring uses the official implementation.
- **Action/API:** schema 3; six commanded joint deltas plus absolute gripper, at most 16 actions. Both adapter versions track applied commands from the new HOME and constrain J1/J3 and joint origins. The baseline commanded-motion envelope was 14 mm per step; the feedback version's tighter envelope is described above.
- **Training/eval isolation:** real-world training uses no simulated benchmark definitions or seeds; the six mock tasks loaded and reset in the attached engine at all four held-out seeds, with no initial arm safety violations.
- **Packaging and runtime:** offline checkpoint and local VLM/tokenizer paths; no privileged data at inference. Both passed the attached starter's `ALL PASS` self-test and ran the full shared benchmark with both adapter versions. Neither is a release candidate: the original adapter hit protective stops, and the feedback adapter still completed no task. Judged-hardware performance is unverified.

## Dataset limitations

- The team's `real_episodes_to_competition_policy_gap.md` audit confirms a train/inference mismatch. At 20 Hz, the real-data trainer pairs observation `t` with `clip(q_meas[t+1] − q_meas[t], ±0.05)` from the same episode. At inference those denormalized predictions are requests relative to the persistent controller target, initialized at the attached pack's HOME, not relative to the measured state. Servo lag, clipping, and controller state make the original commands unrecoverable from the finite difference alone. Gripper labels retain their source semantics (0 closed, 1 open, recorded range 0–0.8), and each training dataset gets its own fresh mean/std statistics.
- The real data lacks goal images, has limited recovery/initial-state coverage, and demonstrates bolt and nut fixture subtasks separately rather than the competition's sequence. Camera timing beyond indexed 20 Hz pairing has not been independently validated. Raw rollout MCAP might permit partial command recovery but is unvalidated; hand-guided episodes lack that stream.
- The synthetic comparison uses attached-pack observations immediately before the expert command. Its recorder saves the safety-filtered increment sent to the simulator, with expert noise disabled. The archive does not separately record the pre-filter intent, engine-applied target displacement, or achieved motion; no claim is made that these are identical. No SimReady expansion or mixed data was needed to launch these comparisons.
- The `RL-ground-zero` generator at `ef1dabf` passes clean and submitted deltas to its recorder, but that branch's LeRobot writer stores a measured/servo-projected absolute pose as the arm `action`, not the deltas. Treat that dataset as a separate proxy-label source unless the producing team exports and validates the command fields. Do not mix it into the exact-command comparison as-is.

## Model limitations

- Both runs use the same live-camera/instruction architecture; neither tests goal conditioning or explicit recovery training. The 16-step predictor executes eight steps between observations, so errors can accumulate between model calls. A safety envelope on proposed motion does not guarantee the measured arm stays inside all official limits.
- The two runs compare available data recipes, not label semantics in isolation: simulated versus real camera appearance, tasks, sample counts, and initial-state coverage also differ. A weak real-data score alone is not a reason to reject SmolVLA.
- If SmolVLA is selected, first validate a larger exact-command set with per-field action provenance and measure pickup and placement separately. Then improve measured safety margin and test shorter execution prefixes on the same held-out seeds before considering goal conditioning or targeted recovery data. Do not treat a passing SDK self-test as evidence of either safety or task success.

### Real-data rollout inspection

[Diagnostic replays](https://modal.com/apps/zeroshot/main/ap-a8OpHWZCxRZdNg49LaGxNk), seed 9000: the arm moved around the tray, but in the sampled beginning/middle/end left-camera frames the target stayed at its starting table position in both public tray and mock standing-bolt tray. Both scored zero and ran all 1,200 steps; final and peak engine-reported placement progress sampled at chunk responses were both zero. These snapshots do not establish that no transient contact or grasp occurred. The scorer does not expose a separate stable-pickup event in this report.

## Reproduce

### Independent exact-command pilot

The independent collector reuses the original attached-pack expert and command envelope rather than importing any RL-ground-zero artifacts. It runs the `a4979fc` v13 engine (equivalent to `60b22ac`) and expert harness `46885d9` with `RC_SAFETY_STOP=enforce`. The four training compositions are M24 bolt to tray, M30 nut to tray, M16 bolt to bore and M36 nut to hex pocket, with quotas 45/35/20/20. Spawn XY, yaw and pose use task-pack parameters; the official public profile supplies appearance, camera, room and fixture variation. All task definitions are checked against the six mock compositions, and training seeds are restricted to 61000–61999. No noise is added.

Workers screen seeds without rendering, then replay only the successful action streams with EGL. Each replay must match the original pre-step proprioception, post-step commanded target, measured joints and final official points, with no protective stop. The v3 export contains all six camera streams, language, the exact submitted six deltas and gripper command, separate before/after controller targets and measured positions, and a hashed manifest with per-episode receipts. The original SmolVLA recipe still uses only the current views, instruction and proprioception; the pilot records goal images without introducing a goal-conditioned model change.

```sh
modal run smolvla/modal_run.py::independent_pilot --tag <new-pilot-tag>
modal run smolvla/modal_run.py::train_final \
  --dataset-uri 'smolvla-independent-pilot-1795877809:/<new-pilot-tag>/lerobot' \
  --manifest-sha256 '<passing-preflight-sha256>' --action-mode delta \
  --dataset-ready --tag <new-pilot-tag>
modal run smolvla/modal_run.py::rescore --tag '<checkpoint-tag-from-train-final>' \
  --output /path/to/independent-pilot-benchmark.json
```

The generation app requests one GPU (H100 → A100 → A10G) with 16 CPUs and uses up to 16 simulation workers. CPU-only LeRobot export and preflight run after the generation container. In the first four-worker EGL smoke, three of nine attempts succeeded (one per tray/hex task; M30 bore 0/6, including five force stops); the diversity gate correctly refused to export. A headless comparison over 20 identical seeds each yielded 7/20 for M16 bore, 0/20 for M24 bore, and 0/20 for M30 bore. The pilot uses the M16 composition rather than weakening any safety limit.

[Generation run `pilot-egl-r2`](https://modal.com/apps/zeroshot/main/ap-EgnvJd7Nv2AWoMiWxFBY0I): Modal fulfilled the H100 request with an H200; all 16 workers reported the NVIDIA H200 OpenGL renderer. The workers produced **120 replay-verified episodes from 172 attempts (69.8%)** in **198.3 s (36.3 demos/min)**, including raw staging but not queue time, volume commit or LeRobot export. Mean sampled GPU utilization was **80.3%**; child processes averaged **12.6 of 16 requested CPU cores**. Estimated generation compute for that interval was **$0.31** at [published Modal rates](https://modal.com/pricing), excluding CPU export, startup/commit time and storage.

| Composition | Accepted / attempted | Rejected for protective stop |
|---|---:|---:|
| M24 bolt to tray | 45 / 45 | 0 |
| M30 nut to tray | 35 / 36 | 0 |
| M16 bolt to bore | 20 / 71 | 22 TCP force |
| M36 nut to hex pocket | 20 / 20 | 0 |

This curated set covers just four single-object compositions; successful-only screening selects for poses the expert can solve and does not teach recovery from rejected approaches. Training on it changes quantity, task mix and visual coverage together, so the benchmark cannot isolate those contributions.

**Planning checkpoint, Sat 28 Nov 17:46 London.** The 120-episode run is a throughput measurement for the previous expert and task mix, not the newly requested 200-episode pilot. Its CPU export had started encoding about 75 of the 120 episodes after roughly eight minutes; full export validation was still pending. No independent checkpoint or new official score exists. The retained benchmark reference is the synthetic feedback checkpoint at **0.182 estimated weighted score**.

| Phase | Optimistic | Realistic | Worst case if capacity eventually becomes available |
|---|---:|---:|---:|
| Pin and smoke-test the requested RL-ground-zero expert, expanded task mix and capture pipeline | 30 min | 60–90 min | 3 h |
| Generate and replay 200 successful episodes | 6–10 min | 15–30 min | 60–90 min |
| Convert and validate the 200-episode dataset | 18–22 min | 25–35 min | 60 min |
| Initial fine-tune, including staging and checkpoint writes | 8–12 min | 15–25 min | 60 min |
| One full 32-repetition closed-loop evaluation and official scoring | 17–22 min | 30–50 min | 90 min |
| Scale 200 → 500, including replay and export | 35–45 min | 60–95 min | 3 h |
| Scale 500 → 1,000, including replay and export | 55–75 min | 1.5–2.5 h | 5 h |
| One further fit and up to two full checkpoint comparisons | 45–60 min | 1.5–2.5 h | 4 h |
| Final offline packaging, attached self-test and submission review | 20–30 min | 45–60 min | 90 min |

Generation estimates use 36.3 replayed demos/min as the ceiling observed on the simple mix and budget for lower expert success and longer episodes in insertion, sequencing and recovery. Conversion estimates use the observed roughly nine episodes/min; the prior 43-episode fit took 355.8 s on A100 80 GB and the prior eight-way feedback rescore took about 17 min, including startup and self-test. Less evaluation concurrency, larger videos or queued accelerators increase wall time; no estimate bounds a GPU outage. Re-estimate after the requested expert's smoke and after the 200-episode score. Skip scaling and optional optimisation if the new policy does not show a clear closed-loop gain. Freeze the best eligible checkpoint by **09:30 London on Sunday 29 November**, leaving three hours before **12:30** for final evaluation, validation and an approved submission, if any.

**Early-signal dataset preflight.** The earlier pilot completed with **120 episodes / 28,359 contiguous frames** and passed the independent exporter and the separate training intake gate. The generation app took about **18 min 38 s** end to end, including CPU export and Modal startup/volume commits. The private dataset is `smolvla-independent-pilot-1795877809:/pilot-egl-r2/lerobot`, pinned by manifest SHA-256 `035b4db5b77cd40f49a45baf2c126ec4b6b04f7f54f29ab678546a539e7a32f6`. The early-signal run is distinct from the requested 200-episode pilot and uses the earlier attached-pack expert.

The [early fine-tune](https://modal.com/apps/zeroshot/main/ap-hvA40Eahi0LebX9F7eJsIj) completed all 3,500 updates on H100 using the original recipe. New private run: `final-pilot-egl-r2-early-delta-035b4db5b77c`, with portable snapshots at steps **875, 1,750 and 2,625** plus final weights. Training took **364.8 s** (**402.9 s** measured GPU worker time including staging); estimated Modal compute **$0.5272** before final volume copy/commit, peak PyTorch allocation **2,266 MiB**.

The [full benchmark](https://modal.com/apps/zeroshot/main/ap-O8KXVQe1uBwfMve3LgZF6w) passed the offline starter self-test and ran the feedback adapter on all eight tasks × seeds 9000–9003, with a three-container cap. Official mean points: **0.012732 public**, **0.000000 mock**; estimated weighted proxy **0.003183**, versus **0.181867** for the earlier 43-demo synthetic feedback baseline. The estimate is not a hidden leaderboard score. All **32 repetitions** reached the step limit: **0/32** sustained pickups, placements, completions or protective stops; all repetition-level failure stages were `no_grasp`. One of 44 targets had bilateral contact, maximum lift **1.38 mm**, and no retention interval was measurable. Peak sampled flange speed **0.243 m/s**, peak sandbox GPU **2,228 MiB**; /act mean/p50/p95 **251.0/248.7/268.6 ms** over 4,800 calls. Benchmark elapsed **27 min** including GPU queue/self-test; scored A10 tasks used **2,116.4 GPU-worker s** (**$0.834** estimated, excluding self-test/startup). Keep the earlier baseline rather than selecting this final checkpoint.

**Revised 200-episode pilot.** The collector vendors only the exact controller file from RL-ground-zero revision `3bb05986e12453c6eead73197c41d09140c45963` (SHA-256 `7c3778dc6d75a6648c5b25a254cb506597eaae890c1598ec52e0ac6dad7bc171`); no dataset or training environment is reused. The official environment enforces protective stops, including force limits. Task definitions are compared against the public variants as well as all six mock tasks. The revised mix includes bolt and small-washer tray placement, M16/M24/M30 insertion, M30/M36 nut seating, washer-over-bore placement, ordered washer-then-nut sequencing and dedicated grasp/alignment recovery. M24 nut seating was dropped after its first smoke recorded **20/20 TCP-force stops**; no limits were relaxed.

The revised expert runs with DART-style Gaussian joint perturbations (standard deviation 0.05 times the 0.05 rad command envelope); the guarded nominal command is stored separately from the exact submitted command. The grasp scenario omits the first close through the lift, then admits a successful episode only after a real miss and a subsequent lift. The alignment scenario offsets the first above-hole approach by 12 mm and requires observed lateral error to fall from over 8 mm to at most 5 mm, followed by successful insertion. On H100 EGL, the grasp smoke scored **99.739** (recovery observed) and the alignment smoke scored **81.995** (lateral error **11.19 → 1.27 mm**); the smaller washer tray smoke scored **105.000**. These are expert training episodes, not checkpoint benchmark scores. The full run `pilot-v2-3bb0598-200-r1` was launched after all retained families and both recovery scenarios passed smoke checks.

The [revised run](https://modal.com/apps/zeroshot/main/ap-GOmA3baYtbhvnr3xQTjm5r) generated and replayed **200 accepted episodes from 405 attempts** in **402.8 s** (29.8 accepted/min, 49.4% acceptance) on one H100 with 22 simulation workers. Mean sampled GPU utilization was **81.3%** and child CPU usage **13.6 cores** out of 24 requested. The collector rejected all **94 TCP-force stops**. Estimated GPU-container compute through raw staging was **$0.60**, excluding volume commit and CPU conversion. The subsequent CPU export took around **25 min** (**$0.34** estimated at 12 CPU/32 GiB requested) and preflight rejected it: `ValueError: invalid video locator for episode 5: observation.images.camera1`. No revised dataset passed training intake and no revised fit was launched. The raw replay-verified episodes remain staged; diagnose the encoded locator before retrying conversion, with no need to generate more episodes.

MimicGen-style segment retargeting is deferred: transformed actions would require fresh contact, replay and safety validation under the official physics. The first experiment keeps the proven controller path rather than mixing generation methods.

### Accelerated critical path

On four replay-verified episodes sampled across the earlier pilot's four tasks (1,122 frames, 168 MiB of compressed input; local eight-core v13 container), the CPU writer spent **9.62 s** in measured phases: **6.00 s** feeding frames to the streaming encoder, **1.63 s** saving episodes, **1.74 s** loading NPZs, and **0.24 s** finalizing, hashing and preflighting. These times exclude download, process startup and volume staging. The previous full Modal conversion delivered about **9 episodes/min** end to end; the local sample is not a capacity estimate. The original encoder already uses H.264 ultrafast. Keep the same views and resolution, overlap independent writers instead, and report phase timings on each shard.

- `independent_pilot --revised --sharded --tag <new-tag>` assigns each worker's disjoint seed stripe to one of two shards. One concurrent GPU container generates/replays them; up to two CPU workers convert the completed shards. The join verifies each pinned shard, preserves the encoded video bytes, rebuilds only episode/data indexes and aggregate statistics, then checks the whole dataset against exact coverage quotas and passes it through full preflight. The unsharded 200-episode job already running was not restarted.
- Train as soon as the **200-episode** final export passes intake. The early-signal 120-episode fit took **364.8 s** on H100; budget **8–15 min** including staging and startup for the next fit. It can overlap the tail of the earlier benchmark (three evaluator GPUs plus one training GPU). Do not allocate checkpoint-screen GPUs until there is room within the four-container cap.
- For intermediate checkpoints, use `rescore --tag <training-tag>@875 --protocol screen --max-containers 3 --output <new-file>` (8 tasks × seed 9000, 600 steps; diagnose progress, not a competition score). The full comparison keeps seeds **9000–9003** and the official horizon. Reserve **9100–9103** for a final comparison of shortlisted models, never for training or screening. Those seeds are now also rejected by dataset intake.
- The checkpoints are inference-portable weights and processors, not training-resume state. Continuing from weights can avoid an initial restart, but it would be a new optimizer schedule rather than a true resume. For an eventual continuation experiment, preserve input/action normalization for a comparable mixture and checkpoint optimizer/RNG/update state. If the expanded mix changes normalization materially, use a separately tagged fit and compare it against the unchanged checkpoint. Do not displace the comparable 200-episode fit to implement this before the pilot score.

From a validated 200-episode export, budget **8–15 min** for fit, then **30–50 min** for the full comparison with modest GPU concurrency; a single screen should take **5–12 min**, overlapping only as GPU capacity permits. Reserve **30–50 min per shortlisted model** for the independent held-out benchmark and **45–60 min** for offline packaging/validation after selecting a checkpoint. The two-shard path aims to leave about **12–20 min** for the last shard and join by overlapping the earlier conversion with generation; this overlap has not yet been timed end to end. The revised pilot's **29.8 accepted/min** raw rate implies about **10 min** of generation/replay per 300 additional successes at the same mix and availability, or **27 min** per 800, before volume commits and queueing. Full CPU staging and encoding, not that raw rate, determine the scaling deadline. Only scale if the validated pilot shows meaningful completion or clear closed-loop improvement; skip MimicGen, additional full intermediate benchmarks and the 1,000-episode extension first if they threaten tonight's selection window.

### Revised pilot re-export and diagnostic

The original export's queue warnings were reproducible on one replay-verified raw episode: slowing the encoder caused the old queue to drop frames and preflight to reject the camera1 locator. The repaired writer preflighted all **422 frames** of that episode under the same delay. The CPU audit of the 120-demo fit confirmed that the trainer used the submitted target-relative delta, with arm standard deviations **0.00535–0.01384 rad**, gripper targets in **[0, 1]**, and contiguous action chunks starting at the corresponding observation. On eight training frames, open-loop arm RMSE was **0.00810 rad** versus **0.00994 rad** for zero deltas, and gripper MAE was **0.01309**. This is not evidence of closed-loop pickup.

The four-shard re-export of the revised pilot passed preflight with **200 episodes**, **59,329 frames**, all 11 task quotas and no encoder-drop warnings. The recovery audit retained all six grasp episodes with corrected nominal gripper labels; the submitted commands and raw artifacts were unchanged. Alignment seed **66004** completed without correcting the injected miss in the same attempt and was excluded. Only that episode was replaced, by replay-verified seed **66362** (44.22 → 1.11 mm lateral error). The validated export is `smolvla-independent-pilot-1795877809:/pilot-v2-3bb0598-200-reexport-r4/lerobot`, manifest SHA-256 `4caaddd9acbc3382af7f6efc7472e5ec8c8a4e99fbdf1dca07b9256268be8e2a`. The successful recovery-audit, targeted replacement, export and merge run took about **12 min** wall-clock.

The separate tray overfit diagnostic uses eight replay-validated demonstrations (four M24 bolts and four M30 nuts, 1,468 frames) from the 120-demo pilot. Its H100 fit used the original 3,500-update recipe and took **309.6 s** of training time (estimated **$0.462** in training-container compute). On the original task/seed pairs, the expert reproduced **8/8** placements; the fitted policy reproduced **0/8**, with maximum lift **3.61 mm**, **two TCP-force stops**, and mean **0.092** official points versus **102.107** on exact expert replay. The policy first closed its gripper 58–266 steps late. This is a diagnostic, not a generalisation benchmark or evidence for scaling.

The trace shows measured joint RMSE against the expert exceeded **0.05 rad** within **6–8 steps** on every run. The production feedback adapter modified the first command of all eight runs and changed **7,144 of 8,362** applied steps (threshold 1 µrad); it also changed the exact expert labels by **0.0084–0.0113 rad** at the initial states. The earlier data generator does not enable the production feedback branch. On 32 matched observations, action round trips, timestamp/chunk alignment, camera assignment and shared model preprocessing checked out; arm RMSE was **0.00261 rad** with decoded training frames versus **0.00325 rad** with live frames. These checks confirm command-path mismatch and approach drift before the missed grasp; they do not isolate feedback, image acquisition and policy error as independent causes. Traces are stored in `smolvla-overfit-diagnostics:/pilot-overfit-tray8-rollout-personal-r2` in the personal workspace.

In-flight team-workspace artifacts are preserved. Modal verified the session-only credentials against `oparaugunna`, subsequently confirmed as the intended personal workspace. New diagnostic and evaluation jobs use that workspace, with input artifacts copied read-only from the team workspace.

#### Eight-demo follow-up: feedback and live image acquisition

The same checkpoint and eight original setups were rerun in `oparaugunna`, with official engine stops enforced in both variants. The feedback-off variant disables only the policy adapter's feedback branch, retaining the non-feedback command envelope used by the earlier generator. The image variant keeps full feedback and uses live renders at the training resolution, the original JPEG/padding path, and a causal H.264 round trip through the training codec settings. The latter approximates decoded training frames; it encodes only queried frames and does not replay saved observations.

| Variant | Placements | Median / largest peak lift | First close minus expert (steps) | TCP-force stops |
|---|---:|---:|---:|---:|
| Full feedback, standard live images | 0/8 | 0.00 / 3.61 mm | +58 to +266 | 2/8 |
| Feedback off, standard live images | 1/8 | 141.03 / 189.55 mm | −18 to +34 | 7/8 |
| Full feedback, training-style live images | 0/8 | 0.00 / 4.04 mm | +51 to +283 | 4/8 |

Feedback-off improved lift and brought closure closer to the demonstration, but the engine stopped seven of the eight trials. Only M24 bolt tray seed 61001 placed successfully (126.01 mm peak lift, first close at step 95 versus expert step 69). Training-style imaging alone did not restore pickup under full feedback. This supports aligning training commands with the deployed adapter rather than shipping the relaxed diagnostic configuration. No scaling was launched. Per-step traces and summaries: `smolvla-overfit-diagnostics:/pilot-overfit-tray8-ablation-r1-feedback-off` and `smolvla-overfit-diagnostics:/pilot-overfit-tray8-ablation-r1-training-images`.

#### 200-demo checkpoint selection and official benchmark

The fit finished in `zeroshot` (3,500 updates; **315.8 s** training including checkpoint saves, **$0.483** estimated training-container compute). The midpoint `@1750` and final weights were copied to `oparaugunna` for the [screen and benchmark](https://modal.com/apps/oparaugunna/main/ap-Rx3zfNPpiPOXwujaYZ5D2F). The 600-step screen on seed 9000 selected the final checkpoint: **0.000000 public / 0.200475 mock** versus **0 / 0** for the midpoint, with no completions for either. These screen points are not directly comparable to the full benchmark.

The final checkpoint `final-pilot-v2-3bb0598-200-r4-delta-4caaddd9acbc` ran with the unchanged production feedback adapter on **8 tasks × seeds 9000–9003**. It scored **0.000000 public**, **0.070917 mock**, and **0.053188 estimated weighted** (25% public / 75% mock), below the **0.181867** retained baseline. All 32 repetitions reached the step limit: **1/32** task-level sustained pickups, **0/32** placements, **0/32** completions, and **0/32** protective stops. Failure stages: 31 `no_grasp`, one `dropped`. Four of 44 individual targets had sustained pickups; peak lift was **140.72 mm**, and the large nut in `mock_m36_then_m24` on seed 9000 stayed held through all sampled transport steps. /act latency was **279.9 / 300.0 / 313.7 ms** mean/p50/p95 over 4,800 calls. Full evaluation took **22 min** after screen selection, with **2,310.4** scored A10/A10G worker seconds (~**$0.91** estimated at the earlier benchmark rate, excluding self-test/startup). The weighted number is a benchmark proxy, not a hidden leaderboard score. **Held-out seeds 9100–9103 were not run** because the result did not exceed 0.182. Keep the original baseline.

#### Feedback-aligned tray diagnostic

The eight original M24 bolt and M30 nut tray setups were recollected with the production feedback transform, holding measured joints fixed within each eight-step query window as deployment does. Each step records pre-adapter intent, exact submitted command (including gripper), applied target and measured joint positions separately. LeRobot keeps the submitted command in `action` and the pre-adapter intent in `adapter_intent`. The fit samples observations at the same eight-step query boundaries and learns intent, not already-transformed commands. Deployment applies the feedback transform once. Exact-intent replay injects the recorded predictor output at the deployment adapter boundary; it tests command and state reproduction, not learned-model accuracy.

All **8/8** expert runs completed and replayed with **zero protective stops**, with 829–1,115 steps per episode. The replay compared every submitted command bit-for-bit and checked commanded and measured trajectories and official outcomes. Strict preflight accepted **8,208 frames** from `smolvla-independent-pilot-1795877809:/pilot-feedback-tray8-r1/lerobot` (manifest SHA-256 `6705748af1490f1468ff6ec95ba8a9d755357f98df45bbb32bae30512b27dbe1`). Collection, rendered replay and raw staging took **247.7 H100 worker seconds** (about **$0.31** requested compute before commit/startup/storage).

Team PRs #7 and #10 were checked on the same eight setups using the same feedback-aware waypoint loop and official safety. Both newer experts also completed **8/8** with zero stops and produced identical results to each other. Their median trajectory was **1,064.5 steps** versus **1,051** for this diagnostic's pinned path; neither improved the completion rate on this tray subset. The already-started fit retains the validated pinned data for a controlled comparison. The broader expert results reported in those PRs were not reproduced in this tray check.

**Controlled visual probe (original eight-demo checkpoint).** Across 24 early observations, mean per-observation arm RMSE over the proposed eight-step prefix was **3.294 mrad** with recorded frames, **3.555 mrad** with correct live frames at matched expert states, **4.053 mrad** with black frames, and **3.979 mrad** after cycling the three live camera views. Black and camera-cycled inputs changed predictions by **1.276** and **1.005 mrad** RMSE relative to the correct live input. On live learner states at those ticks the error against the expert command was **6.779 mrad**; joint-state RMSE versus the expert averaged **194 mrad**. The latter comparison changes robot state and is not an image-only ablation.

An 80 mm counterfactual target displacement along either XY axis with the robot state fixed yielded correctly signed motion in **8/16** reset pairs for both the first action and the summed eight-step proposal. First-action alignment was positive in **3/8** bolt and **5/8** nut reset pairs. This uses forward kinematics of the requested arm commands without simulating the guard or servo. Like PR #8, the result shows image sensitivity without reliable object-directed correction; unlike that PR, the displacement alters only the simulated target and the shuffle here permutes views rather than exchanging donor scenes. It does not establish causation for the closed-loop failures. PR #9's camera calibration/perception branch is an alternative approach, not a validated SmolVLA gain. The probe took **94.1 A100 worker seconds** and is stored at `smolvla-overfit-diagnostics:/pilot-overfit-tray8-visual-r1.json`.

Conversion and preflight logged **155.7 s** across measured phases on the eight episodes (about **$0.025** CPU compute, excluding staging). The feedback-aligned fit completed **3,500 updates** from **1,029 query observations** in **332.1 s** of H100 training (**367.7 s** of measured training-container time, **$0.481** estimated). The final checkpoint `final-pilot-feedback-tray8-r1-delta-6705748af149` and its 875/1,750/2,625-update checkpoints are preserved in the personal workspace. Exact replay success validates the collection/adapter contract only; the fit must still pass the live placement gate before any 200-demo generation.

**Live gate: failed.** The final checkpoint with feedback enabled placed **0/8**, sustained pickup in **0/8**, and triggered **five TCP-force stops**. It averaged **0.0 official points** on these training setups (not a competition benchmark). Peak lift was **3.39 mm**. First closure was **24 steps early to 1 step late** versus the feedback-aligned expert, while the median per-episode peak approach joint RMSE was **88.3 mrad**. No repetition exhausted the 90 s budget (maximum direct policy-call total **37.3 s**, excluding transport). Engine targets matched submitted increments to floating-point precision.

With feedback disabled on the **same checkpoint**, engine limits still enforced, it placed **0/8** with **eight TCP-force stops**, no sustained pickup, and a peak lift of **10.34 mm**. It closed **250–270 steps early**. The disabled version is diagnostic only. The comparison did not pin all runs to identical GPU hardware. The four full-feedback bolt results came from the original [Modal logs](https://modal.com/apps/oparaugunna/main/ap-RZamB60em0djU4pNnsr9aU); that app was interrupted before committing its per-step trace. Only the four missing nut runs were evaluated again, stored at `smolvla-overfit-diagnostics:/pilot-feedback-tray8-live-nuts-r1-{0,1}`; the feedback-off trace is at `smolvla-overfit-diagnostics:/pilot-feedback-tray8-no-feedback-r1`.

**Historical safety receipt audit.** Every task receipt in the available earlier full benchmarks reported `measure`, the contestant pack default: synthetic with feedback (**0.181867** weighted), synthetic without feedback (**0.155474**), real with and without feedback (**0.0** each), 120-demo (**0.003183**), and 200-demo (**0.053188**). Both 200-demo screening receipts also used `measure`. These are historical estimates, not enforced-stop scores; the earlier 200-demo 0/32 stop count does not verify safety. New scored evaluations explicitly set `RC_SAFETY_STOP=enforce` in the engine subprocess and reject receipts that do not confirm it. The feedback-aligned collection and closed-loop diagnostics separately enforce it in their local simulator. Rescoring the exact 0.181867 checkpoint on seeds 9000–9003 requires copying its unchanged private team-volume snapshot to the personal workspace; a corrected score is not yet available.

**Controller-state probe.** On the pinned dataset's 1,029 query rows, the maximum per-joint absolute tracking error was 8.5–23.9 mrad. A CPU-only leave-one-episode-out ridge probe with measured joint/gripper observations predicted the immediate arm intent with **10.21 mrad** RMSE overall and **10.85 mrad** during approach. Adding `target_before - measured_joints` reduced both errors to **5.86 / 5.72 mrad**, but worsened gripper MAE from **0.0794 to 0.0892**. The controller already tracks the target internally from its own commands; the probe used the recorded target as a substitute for that internal quantity. This is predictive evidence for a separate input ablation, not evidence of a closed-loop improvement.

**Execution-prefix probe (original eight-demo checkpoint, feedback and official stops on).**

| Prefix | Placement | Sustained pickup | Peak lift | First close vs. expert | Median peak approach error | Stops / 90 s budget exhaustions | Median per-episode mean call latency |
|---:|---:|---:|---:|---|---:|---:|---:|
| 8 | 0/8 | 0/8 | 3.61 mm | +58 to +266 steps | 469 mrad | 2 / 0 | 180 ms (H100) |
| 4 | 0/8 | 1/8 | 123.84 mm | +24 to +166 steps | 432 mrad | 5 / 3 | 330 ms (A100) |
| 2 | 0/8 | 0/8 | 0.003 mm | +5 to +72 steps | 416 mrad | 5 / 3 | 326 ms (A100) |

The prefix-4 pickup had 100% observed retention during the sampled transport interval but did not place. Prefix 8 stayed below 27.9 s of cumulative direct policy-call time; 4 and 2 each exhausted 90 s on three episodes, before allowing for HTTP transport. Hardware differs by row, so the latencies are not a hardware-matched prefix comparison or evidence of judged /act performance. None was eligible for selection. The completed experiments took **274.6 H100 and 1,263.0 A100 worker seconds**, respectively for 8 and 4/2 (~**$1.28** compute). Artifacts: `smolvla-overfit-diagnostics:/pilot-tray8-prefix-r1-{8,4,2}`.

**Recorded-input intervention (feedback-aligned checkpoint).** Substituting the expert's decoded images and recorded proprioception at each query, without changing the live engine or feedback adapter input, did not recover pickup or placement on either selected seed (61000 bolt, 61250 nut). Peak lift was **0.495 mm** and **<0.001 mm**; neither stopped before its recorded sequence ended. This limited counterfactual argues against live images or learner-state inputs alone explaining both failures; it does not test a reset to expert physics state. It took **104.0 H200 worker seconds** and is stored at `smolvla-overfit-diagnostics:/pilot-feedback-tray8-recorded-inputs-r1`.

**Decision and schedule (21:07 London, 28 November).** Do not generate another 200 demonstrations or run held-out scoring: neither feedback variant met six placements with zero stops. The existing **0.181867 estimated weighted proxy** remains the high score, but the corresponding checkpoint had no official completions. Roughly **27 min** elapsed from the feedback collection launch through the completed diagnostics; completed workers account for about **$2.70** requested compute, or **$3.1–3.4** allowing for the interrupted and duplicate rollout workers. These are estimates, not billing totals.

Best next test per unit time: one tracking-error input ablation on the same eight demonstrations at prefix 8, matched against the existing checkpoint under enforced stops. The fit plus a parallel eight-seed rollout should take about **15–25 min** based on the measured fit and rollout durations. If approach improves but gripper timing still fails, test phase-balanced sampling separately. Defer shorter prefixes, visual model changes and wider data until one configuration completes reliably. If a gate passes, budget **25–55 min** for parallel collection/replay of 200 long episodes and **15–30 min** for overlapped sharded conversion, then **8–15 min** for the fit and **30–50 min** for screening/full scoring. The generation/encoding forecast extrapolates from eight **1,026-frame** average episodes and assumes multiple workers; throughput at that concurrency has not been verified with feedback enabled. Freeze the best eligible checkpoint by **09:30 London Sunday**, reserving the remaining three hours before **12:30** for enforced scoring if needed, offline packaging, self-test and team submission review. Skip extra training, 500–1,000-episode scaling and optional optimizations before cutting that reserve.

**Tracking-error input only (21:23 London).** Reused the same pinned eight episodes and 1,029 prefix-8 queries; appended six values (the policy's commanded target minus measured joints) to the seven original state inputs. The training input uses `target_before` at the corresponding query; the policy derives it from its own submitted commands. The action labels, safety adapter, training seed and recipe were unchanged. The final checkpoint `final-pilot-feedback-tray8-tracking-error-r1-delta-6705748af149` is preserved alongside its three intermediate checkpoints. The H100 fit completed all 3,500 updates in **414.8 s** (**$0.586** estimated measured training compute).

All eight live episodes completed evaluation with protective stops enforced: **3/8 sustained pickups, 0/8 placements, four TCP-force stops**, and no cumulative inference-budget exhaustions (maximum **44.7 s** direct policy-call total before transport). All pickups were nuts (61251, 61430, 61431); corresponding transport retention was **39.2%, 99.5%, 41.3%**. Peak lift was **145.1 mm**. Median per-episode peak approach joint RMSE went from **88.3 to 93.9 mrad**, and the first closure ranged from **53 steps early to 17 late**. The rollout took about **3 min wall-clock** in four workers (**445.9 worker seconds**, roughly **$0.43** requested compute), split across H100 and A100. Traces: `smolvla-overfit-diagnostics:/pilot-feedback-tray8-tracking-error-r1-{0,1,2,3}`. The original setups earned **1.124 average official points**, not a competition score. Pickup improved without a corresponding approach improvement, so the condition for a phase-balanced sampling run was not met. Keep this checkpoint for diagnosis, but do not scale or treat it as submission-ready.

**Tracking-error TCP-force replay.** On CPU, replaying the submitted commands reproduced all four stop steps and forces exactly and matched each logged pre-command joint/gripper state to 0.3 µrad for the joint coordinates (absolute tolerance 3e-7 in each state coordinate). The engine measures the vector sum on the tool, not the gripper squeeze. At the stop, the dominant contributions came from finger/coupler contact with the fixture or table, not opposing finger-to-part squeeze. Nearest expert rows below are matched by joint position only; they are not counterfactual demonstrations from the same contact state. The policy's gripper command and measured opening are in [0,1]; the simulated actuator effort is not jaw force.

| Seed / step / force | Observed phase | Dominant tool contact | Gripper target / opening / actuator effort | Adapter changes in last 25 steps / stop step | Nearest expert vs learner |
|---|---|---|---|---|---|
| 61000 / 907 / 154.1 N | After missed pickup | Right pad on table (112.8 N) and right coupler on fixture (41.3 N) | 0.22 / 0.26 / +6.2 | 25 / requested max 6.59 mrad reduced to zero | 319 mrad joint RMSE; expert 0.29 N |
| 61001 / 622 / 151.9 N | After missed pickup | Both pads against fixture | 0.07 / 0.08 / +6.2 | 25 / requested max 13.12 mrad reduced to zero | 68 mrad joint RMSE; expert 0.29 N |
| 61180 / 1153 / 151.3 N | Late descent, no pickup | Left pad against two fixture geoms (75.9 / 75.3 N) | 0.34 / 0.80 / +6.2 | 17 / submitted −0.54 mm vertical tool motion | 45 mrad joint RMSE; expert 0.30 N |
| 61430 / 850 / 152.9 N | Transport, nut still lifted 115 mm | Right pad against fixture | 0.47 / 0.45 / −6.2 | 25 / requested max 8.53 mrad reduced to zero | 146 mrad joint RMSE; expert 0.21 N |

All four matched expert rows requested gripper target 0; three learner stop steps submitted zero arm delta, so the robot can still load a contact while holding an earlier target. At the last policy query before the stops, flange target/measurement gap was **14.5–17.4 mm**, near the existing 18 mm threshold. The on-policy test changed just that internal threshold from **18 to 9 mm**; it left the learned checkpoint, prefix, official limits and protective stops intact and read no force or contact data at inference.

| Tracking-error checkpoint, enforced prefix-8 gate | Sustained pickups | Placements | TCP-force stops | Budget exhaustions | Peak lift | Median peak approach RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Original 18 mm threshold | 3/8 (nuts) | 0/8 | 4/8 | 0/8 | 145.1 mm | 93.9 mrad |
| Diagnostic 9 mm threshold | 2/8 (bolts) | 0/8 | 0/8 | 0/8 | 140.3 mm | 374.5 mrad |

With 9 mm both bolt pickups (61000 and 61001) retained the part for **100% of sampled transport steps** but never placed it. The other six runs did not pick up. All eight reached 1,200 steps; maximum direct cumulative policy time was **43.2 s** before transport overhead. The test used **457.3 worker seconds** (three H100 workers and one A100, **about $0.50** estimated) and completed in about **3½ minutes** wall-clock. It was not hardware-matched to all earlier 18 mm runs. The diagnostic configuration and traces are preserved at `smolvla-overfit-diagnostics:/pilot-feedback-tray8-gap9mm-r1-{0,1,2,3}`; the change is not enabled in production. The placement gate remains failed. Stop tightening the threshold on this checkpoint: contact stops improved but approach worsened nearly fourfold and no placement emerged. Review the two retained-bolt trajectories for tray approach/release errors before another fit. The 0.181867 historical checkpoint still awaits staging; the 32-repetition enforced rescore takes an estimated **30–50 min after staging**.

**Retained-bolt approach and release replay.** CPU replay matched the recorded joint/gripper states and reproduced both 9 mm pickups. Neither learner ever had the bolt centre, head and tip simultaneously inside the tray footprint. Both were still holding it on the final step. The missing release command was downstream of a missed tray approach, not evidence that the learner arrived in the tray and failed to open. The expert opening commands released the part successfully even though the normalized measured opening remained below 0.5 when the episode ended.

| Seed | First held lift ≥20 mm, learner / expert (zero-based step) | Closest held approach, learner / expert (tray-centre XY) | Expert release step and distance | Learner maximum commanded opening after lift |
|---|---:|---:|---:|---:|
| 61000 | 952 / 545 | 369.2 / 3.7 mm | 989, 3.7 mm | 0.140 |
| 61001 | 867 / 379 | 221.2 / 0.05 mm | 821, 4.2 mm | 0.151 |

Tested phase-balanced query sampling as a single training change against the original tracking-error checkpoint with the **production 18 mm threshold**. It upweights short gripper-transition phases using inverse square-root phase counts, without oversampling them to equal phase frequency. The phases are pre-grasp approach, acquisition around the first closing command, closed carry, and tray release (including action chunks that predict the opening). Labels come only from the recorded gripper commands. The same eight episodes, tracking-error input, normalization, seed, prefix, action labels and 3,500-update recipe were retained. I did not test a contact-triggered arm-target reset: both retained-bolt rollouts avoided stops yet still missed the tray. Forcing the gripper open would not have solved their spatial approach error.

| Tracking-error model, production 18 mm, enforced prefix-8 gate | Sustained pickups | Placements | TCP-force stops | Budget exhaustions | Peak lift | Median peak approach error |
|---|---:|---:|---:|---:|---:|---:|
| Uniform query sampling | 3/8 | 0/8 | 4/8 | 0/8 | 145.1 mm | 93.9 mrad |
| Phase-balanced query sampling | 3/8 | 0/8 | 2/8 | 0/8 | 164.5 mm | 140.2 mrad |

Counts of unique approach/acquisition/carry/release queries were **338/31/636/24**; weighted expected draw shares were **34.0%/10.3%/46.6%/9.1%**. The H100 fit took **430.7 s** (**$0.623** estimated); the all-H100 rollout used **404.9 worker seconds** (**about $0.51** estimated). Roughly **12 minutes** elapsed from fit launch through all eight results. The maximum cumulative direct policy-call time was **34.6 s** before transport overhead. The uniform and phase-balanced runs were not fully hardware-matched. The phase-balanced checkpoint `final-pilot-feedback-tray8-tracking-phase-r1-delta-6705748af149` and intermediate checkpoints are preserved in the personal workspace; traces are at `smolvla-overfit-diagnostics:/pilot-feedback-tray8-tracking-phase-r1-{0,1,2,3}`. No placement appeared, so this is not a candidate and does not justify longer training or scaling.

**Expert-to-policy handoffs (diagnostic only).** With the same phase-balanced checkpoint, production adapter and enforced stops, I replayed submitted expert commands to a query boundary, then switched to closed-loop SmolVLA, initialized with the actual commanded target. Handing over after an expert pickup yielded **0/2 placements, 1 TCP-force stop** (61000 stopped at step 875; 61001 reached the step limit still holding). Handing over just before the expert opening command yielded **2/2 placements, 0 stops** (61000: steps 984 → 997; 61001: 816 → 829). The final reports cover two H100 workers and **80.4 worker seconds** (about **$0.10** at the rollout rate, excluding the partial release-worker attempt aborted by the runner and retried). Traces are at `smolvla-overfit-diagnostics:/pilot-feedback-tray8-stage-handoffs-r1-expert-{lift,release}-prefix`. This shows the checkpoint can finish a release from these two expert arrival states, but supplying an expert pickup alone is insufficient. It points to improving transport before modifying the release logic. Neither handoff uses only policy observations end to end; neither counts toward the gate or qualifies as a candidate.

### Candidate-v0: enforced official comparison (9000–9003)

The phase-balanced tracking-error checkpoint was the fallback because it tied the uniform fit on pickups and had fewer protective stops in the eight-setup gate. The original 43-demo checkpoint was not available in the personal workspace. The official comparison used the unchanged production adapter and verified `safety_stop: enforce` on all eight task receipts.

| Repetitions | Public points | Mock points | Estimated weighted proxy | Sustained pickups | Placements | Completions | Protective stops |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 18 (2 public, 16 mock) |

Mean/p95 official /act latency was **270.9/320.7 ms**. The comparison used **1,648.3 scored A10/A10G worker seconds** (about **$0.65**, excluding self-test and packaging). The unchanged `e28cf54` policy code and checkpoint are privately packaged at `smolvla-ur12e-models-1795877809:/candidate-v0` in `oparaugunna`. It contains separate `repo/` and `weights/` directories (mount the latter at `/weights`), the enforced benchmark receipt, offline self-test ending `ALL PASS`, and file checksums. This is an integration-tested fallback, not a reliable or recommended submission. No publication or submission was made.

### Observation-only tray transport experiment

The opt-in `smolvla.tray_transport:TrayTransportPolicy` keeps SmolVLA for approach/grasp. It admits only simple single-part tray instructions and fits the tray centre from episode RGB silhouettes against the published camera rig, following team PR #9. The fit requires support from at least two views and does not use nominal tray position as a fallback. PR #10's stable gripper monitor uses simulator pad contacts; the hybrid instead uses a conservative proxy from its last applied gripper request, stable measured opening and palm lift computed from measured joints. After handoff it raises vertically, carries at clearance, lowers, opens only within measured pose tolerance, and retreats. Both stages use the same production feedback adapter once. Simulator contacts and part poses are used only by the evaluator.

| Enforced eight-setup gate, phase-balanced checkpoint | Pickups | Placements | Stops | Cumulative budget exhaustions | Peak lift |
|---|---:|---:|---:|---:|---:|
| SmolVLA only | 3/8 | 0/8 | 2/8 | 0/8 | 164.5 mm |
| Observation-only hybrid | 3/8 | 1/8 | 0/8 | 0/8 | 185.5 mm |

The tray fit returned a destination on 8/8 setups. The handoff fired on seven setups, four without an evaluator-confirmed sustained pickup. Bolt seed **61181** completed at step **929**, scoring **78.693**. Nut seeds **61251** and **61430** reached the lowering phase but never opened. On 61251 the measured palm got as close as **11.2 mm** to the controller's release waypoint (the gate required **8 mm**); it spent **416 steps** in the lowering phase, so a late handoff alone does not explain that failure. This test did not isolate what kept the palm out of tolerance. Seed 61431 never reached handoff. More reliable grasp detection and acquisition are needed before a revised transport test can meet 6/8.

The rollout used **322.2 GPU worker seconds** across two A100 and two H100 workers (about **$0.32** estimated scored-worker compute). Maximum cumulative direct policy time was **29.7 s** before HTTP overhead; the comparison was not fully hardware-matched. Traces are at `smolvla-overfit-diagnostics:/pilot-feedback-tray8-hybrid-r1-{0,1,2,3}`. The hybrid did not pass the gate, so it was not benchmarked or substituted for candidate-v0. The production entry point is unchanged.

### Unchanged hybrid: enforced 9000–9003 comparison

The official evaluator ran the unchanged hybrid from `6b5fb85` on all eight public/mock tasks and seeds 9000–9003 with the phase-balanced checkpoint at prefix 8. All eight engine receipts reported `safety_stop: enforce`.

| Policy | Public points | Mock points | Estimated weighted proxy | Pickups | Placements | Completions | Stops |
|---|---:|---:|---:|---:|---:|---:|---:|
| Candidate-v0 | 0 | 0 | 0 | 0/32 | 0/32 | 0/32 | 18/32 |
| Unchanged hybrid | 0.005736 | 0 | 0.001434 | 0/32 | 0/32 | 0/32 | 21/32 |

The entire score came from bolt-to-tray seed 9000 (0.045887 points; no sustained pickup). The hybrid beat candidate-v0 and do-nothing on score only; it triggered three more protective stops than candidate-v0 and 21 more than do-nothing. This is not a reliable submission. Mean/p95 official `/act` latency was **227.0/267.0 ms**, with **39.38 s** maximum cumulative call time. The comparison took **1,386.1 scored worker-seconds**, about **$0.55** excluding self-test and packaging. The full receipt is `/home/ubuntu/smolvla-abs-shared-audit/hybrid-enforced-9000-9003.json`.

The exact scoring code and weights were preserved privately at `smolvla-ur12e-models-1795877809:/candidate-v1` in `oparaugunna`, with `weights/` mountable at `/weights`, the receipt, checksums, and offline self-test ending `ALL PASS`. Candidate-v0 was preserved. Nothing was published or submitted.

### Tray pickup ablations

The grasp monitor now counts an opening as blocked only when it remains at least 0.04 (normalized opening) above the last applied closing request. A stable 0.20 measurement on a 0.20 request is not evidence of obstruction. This post-benchmark fix is not in candidate-v1.

The visual-verification ablation localizes a single moved part using PR #9's calibrated two-view ray intersection and current-vs-goal image differencing, without the PR's learned landmark checkpoint. It checks two side-camera patches against the part displacement predicted by a small proprioception-guided lift rather than using simulated contact. On rejection it reopens and returns control to SmolVLA. The guided ablation adds only an open-gripper move toward a localized pre-grasp hover, then returns the final grasp to SmolVLA. All commands went through the same production feedback adapter once. The gate used the same eight setups and checkpoint, prefix 8, and enforced stops.

| Policy | Pickups | Placements | Stops | Budget exhaustions | Peak lift | Max direct policy time |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged hybrid | 3/8 | 1/8 | 0/8 | 0/8 | 185.5 mm | 29.7 s |
| Relative blockage + visual verification/retry | 4/8 | 0/8 | 2/8 | 0/8 | 187.2 mm | 37.6 s |
| Add camera-guided pre-grasp | 2/8 | 0/8 | 1/8 | 0/8 | 145.0 mm | 57.0 s |

The visual variant found one candidate on five setups. Six reached a verification/reopen phase; only seed 61430 subsequently entered transport, reaching lowering but not release. The guided variant entered its transit and hover stages on those same five setups and returned control to SmolVLA at the 224-step cap in all five; neither of its two pickups used guidance. No guided episode activated transport. These runs do not isolate the relative-blockage change from visual verification/retry, were not hardware-matched, and do not justify promoting either variant or scaling data. Before another control gate, measure source-localization and held-part tracking recall against evaluator labels without moving the arm.

The completed workers used **361.5 s** for verification and **467.3 s** for guidance (roughly **$0.8 combined**, excluding startup and storage). Traces are at `smolvla-overfit-diagnostics:/pilot-feedback-tray8-{verified,guided}-r1-{0,1,2,3}`. Candidate-v1 remains the unchanged benchmarked package.

### Offline tray-perception audit

Replayed the eight corrected expert trajectories with the enforced engine and separately replayed the same arm commands with the jaws open to collect labeled empty lifts. Estimators received only camera images and joint-derived palm motion. Simulator seat/part positions and pad contacts were used only to score predictions.

| Perception check | Result |
|---|---|
| Tray centre, 20 mm horizontal tolerance | 8/8 localized within tolerance; median 7.8 mm, max 17.4 mm |
| Source part, 25 mm 3D position tolerance | 3/8 recall; 3/6 precision (one candidate on six scenes) |
| Held-part visual check, original translation-only search | 17/64 recall; 17/17 precision; 0/63 empty-lift positives |
| Held-part visual check, rotation-aware search | 16/64 recall; 16/16 precision; 0/63 empty-lift positives |

The held labels require bilateral pad contact and at least 20 mm lift, and the empty labels require less than 10 mm lift without that held condition. Windows are repeated observations from eight setups, not 127 independent scenes; the no-false-positive result does not establish field precision. The patched search accounts for palm rotation, and retries now refresh the part position and patches from new side images after reopening, but rotation alone did not improve recall. Source localization and held-part recall are the measured perception bottlenecks. The tray fit errors may still matter to release and do not rule out other failures. Do not rerun the visual/guided gates until there is a materially better part detector.

### Candidate-v1 protective stops

The original enforced receipt logged 21 stops, all TCP net-force stops and all on repetitions without an evaluator-confirmed sustained pickup. The per-task counts (out of four) were: mock bolt on washer **4**; mock M36 then M24, mock washer over hole, mock standing bolt tray, mock washer on standing bolt, and mock M24 decoy **3 each**; public bolt and nut to fixture **2**; public bolt to tray **0**.

The original comparison stored only summaries, not submitted commands or episode IDs. IDs are random at reset and salt the policy's action noise, so rerunning the same task and reset seed does not reconstruct the original motion. A fresh all-task run of the pinned candidate-v1 package captured submitted commands for CPU replay; its contact diagnoses apply to those new trajectories, not individually to the original 21.

The fresh run produced 16 TCP-force stops. CPU replay matched all 16 stop steps and forces as well as every recorded joint state and target. All 16 were in a gripper-close phase without pickup. At the stopping step, the largest contributor to the net force was contact with the table on eight repetitions and with the fixture on eight; no part was the dominant contact. Seven had at least one zero arm command in the final 25 steps. Zero arm delta leaves the position target in place; it does not unload contact. All 16 showed more than 5 mm flange tracking error near the work surface at an observation boundary in the final 25 steps.

The recovery ablation used only measured joints, palm height, and the policy's own target. When the palm was low and flange lag exceeded 5 mm, it recentered the target toward the measured pose and requested a small upward move without changing the gripper. Recovery used the production feedback adapter once and was tested as the only change to the pinned candidate-v1 code. A seven-repetition gate used the official tasks, scorer, and enforced engine, with paired policy episode identifiers to control the model's sampled noise. The identifiers were fixed for this diagnostic only.

| Gate task | Reps | Candidate-v1 stops | Recovery stops |
|---|---:|---:|---:|
| Bolt to tray | 1 | 0 | 0 |
| Bolt and nut to fixture | 2 | 1 | 0 |
| Mock bolt on washer | 2 | 2 | 2 |
| Mock washer over hole | 2 | 1 | 2 |
| Total | 7 | 4 | 4 |

Only the bolt-to-tray repetition scored: **0.099739** for candidate-v1 vs **0.097063** with recovery. Recovery delayed the two stops on mock bolt on washer (steps 267/284 to 662/653) but did not prevent them, and the avoided fixture stop was offset by a new stop on mock washer over hole. There were no completions. The mitigation failed the gate; no full recovery benchmark or candidate-v2 packaging was launched. Commands and exact replay details are preserved in `/home/ubuntu/smolvla-abs-shared-audit/candidate-v1-stop-audit-r1` and `candidate-v1-stop-replay-final.log`; paired gate artifacts are in `candidate-v1-paired-stop-gate-r1` and `candidate-recovery-paired-stop-gate-r1` under the same directory.

### Baseline reproduction

Create a separate SmolVLA worktree (pin `5ded73f` to reproduce the original adapter results) and a detached reference worktree at `46885d9`. Set `RC_BUNDLE` to the extracted pack at `a4979fc`, and `RC_REFERENCE` to the reference worktree. Provision the team's Modal credentials through the environment. In the SmolVLA worktree:

```sh
docker build -t rc-engine:a4979fc "$RC_BUNDLE/engine"
modal run -d smolvla/modal_run.py::initial --output /path/to/initial.json
SMOLVLA_TRAIN_GPU=H100 modal run -d smolvla/modal_run.py::real_baseline --output /path/to/baseline.json
SMOLVLA_TRAIN_GPU=H100 modal run -d smolvla/modal_run.py::experiment \
  --data-tag a4979fc-baseline-data-r1 --tag a4979fc-synthetic-baseline-r1 \
  --steps 3500 --max-seconds 5400 --episode-limit 0 --seeds 9000-9003 \
  --max-steps 0 --tasks '' --prefix 8 --output /path/to/synthetic-baseline.json
```

Use `SMOLVLA_TRAIN_GPU=A100-80GB` if H100 is unavailable and waiting would delay the comparison. Use fresh checkpoint tags to retrain rather than overwriting a baseline. Model weights and training metadata are kept on `smolvla-ur12e-models-1795877809`. The run logs estimated training compute (GPU, requested CPU and RAM) separately from GPU-only cost; neither includes startup/idle, storage, data conversion, or evaluation, and neither is an invoice total. Do not publish or submit without team approval.

To score the feedback adapter without retraining, run `modal run -d smolvla/modal_run.py::rescore --output /path/to/synthetic-feedback.json` and repeat with `--tag a4979fc-real-baseline-r1 --output /path/to/real-feedback.json` for the real checkpoint.

### Exact-command baseline recovery audit

The local VM retains the original collection, conversion, training, and evaluation records, but no matching raw commands, LeRobot export, or weights were found locally or in the four volumes in `oparaugunna`. The original conversion receipt identifies `/smolvla-data/a4979fc-baseline-data-r1/demos` in the team run and lists 43 task/seed pairs totaling 19,358 frames. It does not include hashes of the observations or actions.

The pinned generator, reference, and pack are available, but the historical collector did not explicitly enforce protective stops. Enabling them in a new collection could change the retained episodes or trajectories; matching the frame counts alone would not establish equivalence. The original collection used 36 shards across 18 tasks (seeds 25000–25003), totaling 7,874 worker-seconds; the longest shard took 462 s, before conversion or training. No regeneration, training, or scoring was launched.

Prefer copying the original weights for an enforced rescore, or copying the exact LeRobot export for the pinned 3,500-update, seed-2026 fit under the new `a4979fc-synthetic-baseline-repro-r1` tag. If neither team artifact can be copied, the next independent check is an enforced 9000–9003 comparison of the already-staged 200-demo final checkpoint with its unchanged feedback adapter. Its historical 0.053188 estimate came from `measure` receipts and is not an enforced score. Candidate-v1 remains unchanged.

### Enforced 200-demo comparison and approximate baseline reproduction

Both runs used the personal `oparaugunna` workspace. The 200-demo final checkpoint was not retrained or modified. Its [enforced comparison](https://modal.com/apps/oparaugunna/main/ap-7i8UY2tr03WliRQ4guJFol) used the production feedback adapter with prefix 8; all eight task receipts verified `safety_stop: enforce`. It took about **7m11s** elapsed, with **2,339.8 scored worker-seconds** (about **$0.92** at the previous evaluation rate, excluding self-test and startup). Mean/p95 `/act` time was **266.1/306.0 ms**, and the longest cumulative call time was **45.843 s**. The one stop was TCP force on `bolt_and_nut_to_fixture`, seed 9003 (step 851, 152.1 N). Two individual targets were picked up, but no repetition completed or placed a target.

For `a4979fc-synthetic-baseline-repro-r1`, collection attempted exactly the 43 receipt task/seed pairs using the `5ded73f` expert, the `46885d9` reference, and the pinned v13 pack. It retained the original shard ranges and recorder options, with `RC_SAFETY_STOP=enforce` and success-only recording. All **39 retained episodes** matched their historical frame counts; the other **4/43** differed because TCP-force stops dropped the entire trajectories (below). The result was **17,108 frames**, compared with 19,358 originally. The 25 collection shards totaled 6,999.8 CPU worker-seconds. Matching frame counts is not a byte-for-byte comparison: this is an approximate reproduction, not the original data or checkpoint.

| Dropped task | Seed | Historical frames | Stop step |
|---|---:|---:|---:|
| `train_insert_decoy_1` | 25002 | 578 | 500 |
| `train_stand_0` | 25000 | 566 | 261 |
| `train_stand_1` | 25000 | 596 | 49 |
| `train_stand_2` | 25000 | 510 | 50 |

The pinned LeRobot converter and trainer used all remaining episodes, the original base model, seed 2026, batch 8, LR 1e-4, four loader workers, BF16 and 3,500 updates with a 16-action horizon. [Training](https://modal.com/apps/oparaugunna/main/ap-14bSOM2RB4pVu87PULsJiF) on A100 80 GB took **450.9 s**, about **$0.44** in estimated fit compute. The new tag did not overwrite any previous run.

| Enforced 9000–9003 comparison (32 reps each) | Public | Mock | Estimated weighted proxy | TCP-force stops | Completions |
|---|---:|---:|---:|---:|---:|
| Candidate-v1 | 0.005736 | 0.000000 | 0.001434 | 21 | 0 |
| A: 200-demo final, unchanged | 0.055574 | 0.014784 | 0.024982 | 1 | 0 |
| B: Approximate 43-pair reproduction | 0.075857 | 0.207562 | **0.174636** | 8 | 0 |

The [reproduction comparison](https://modal.com/apps/oparaugunna/main/ap-q1mKqLJrGlN7rm7hLaJr6O) confirmed enforcement on all eight tasks. It took **8m40s**, with **2,300.9 scored worker-seconds** (about **$0.91** at the prior evaluation rate). Mean/p95 `/act` time was **284.5/434.0 ms**, and the longest cumulative call time was **65.192 s**. Three individual targets were picked up, none were placed. Four of the eight stops were on mock washer over hole, which earned no points. The weighted proxy selects B for packaging; A is the lower-stop fallback, and neither has demonstrated reliable task completion. B is not an enforced rescore of the original historical 0.181867 checkpoint.

[Candidate-v2](https://modal.com/apps/oparaugunna/main/ap-X7ZrXmLUDkkyZWEMQ9694u) is private at `smolvla-ur12e-models-1795877809:/candidate-v2`. The package includes the benchmarked policy revision, weights mountable at `/weights`, checksums, the official receipt, and `selftest.log` (`10 passed · 0 skipped · 0 notes`, `ALL PASS`). Candidate-v1 was preserved. Nothing was published, submitted, or merged. The two scored runs plus the reproduction fit account for about **$2.28** in estimated compute, excluding collection, conversion, startup, and packaging; the parallel milestone took about **36 minutes** through packaging.

### Candidate-v2 held-out comparison and stop diagnosis

The unchanged candidate-v2 passed the offline self-test and ran the [official held-out benchmark](https://modal.com/apps/oparaugunna/main/ap-3nWxJPSblj7nlJ3VBNEV8S) on **8 tasks × seeds 9100–9103**, with enforced stops verified in every task receipt. It scored **0.019967 public / 0.091087 mock / 0.073307 estimated weighted**, with **7 TCP-force stops, 0/32 completions**, two individual pickups and no placements. Stops: four mock washer over hole, two public bolt to tray, one mock bolt on washer. Mean/p95 `/act` was **255.6/291.6 ms**, longest cumulative call time **43.749 s**. It took about **7m17s**, with **2,013.1** scored worker-seconds (~**$0.79** at the prior rate). The held-out seeds were not used to choose or gate a mitigation.

In the earlier 9000–9003 comparison, the original eight stops were all TCP-force events, with no sustained pickup on any of those repetitions. Those receipts do not preserve commands or episode IDs, so their individual contact pairs cannot be recovered. A [fresh trace audit](https://modal.com/apps/oparaugunna/main/ap-ldShtn7sZC3MGZiMlwVSVB) reran all eight task/seed pairs plus six scoring controls on comparison seeds, using fixed policy IDs for pairing. Exact CPU command replay matched the measured joints, targets, step and force on all **nine fresh stops**. Every fresh stop occurred during gripper close without pickup.

| Task | Original TCP-force stops | Fresh TCP-force stops | Fresh dominant contact |
|---|---:|---:|---|
| Bolt and nut to fixture | 1 | 1 | Table |
| Bolt to tray | 0 | 1 | Fixture |
| Mock bolt on washer | 2 | 3 | Table ×2, fixture ×1 |
| Mock M36 then M24 | 1 | 0 | — |
| Mock washer over hole | 4 | 4 | Table ×3, fixture ×1 |

Every fresh stop had a nonzero arm command on the stopping step. In the six table-dominant cases, low nearly closed jaws were still commanded downward despite a vertical target gap; in three fixture-dominant stops there was no equivalent low-close vertical trigger. The only substantial scoring control also entered the low-close trigger once, so preserving points had to be tested rather than assumed. The mitigation tested was a directional descent cap: below a measured palm height of −25 mm in robot base coordinates with a gripper command below 0.12, limit intent that deepens the downward target gap beyond 2 mm; leave retreat untouched and apply the production adapter once. This was not a retry of stale-target redirect.

| Paired 9000–9003 subset | Repetitions | TCP-force stops | Sum of raw points | Completions |
|---|---:|---:|---:|---:|
| Candidate-v2 | 14 | 9 | 2.082851 | 0 |
| Low-close descent cap | 14 | 4 | 0.961199 | 0 |

The [descent-cap gate](https://modal.com/apps/oparaugunna/main/ap-vCzm3xnpT2c2EGQVC68lsO) enforced stops in all six task receipts. The cap prevented all three stops on mock bolt on washer and the two public stops, but left all four washer-over-hole stops (three occurred later). Mock bolt on washer supplied all points in both arms; the intact scoring control at seed 9000 fell from 2.018762 to 0.849753 on matching A10 hardware. Bolt-to-tray workers were not hardware-matched (A10G vs A10). The drop in points failed the gate, so no additional mitigation, full comparison or candidate-v3 packaging was launched. The diagnostic arm did not modify candidate-v2. Command traces, CPU replay, and receipts are preserved under `/home/ubuntu/smolvla-abs-shared-audit` in `candidate-v2-paired-stop-audit-r2`, `candidate-v2-stop-replay-r2.log` and `candidate-v2-low-close-guard-r1`.

Skipped the optional tracking-error fit: the rebuilt LeRobot export has measured state and exact submitted actions but no recorded `target_before` or pre-adapter intent. The existing tracking-error recipe switches to those fields and changes the query sampling and loss targets. Reconstructing and validating target state, then separating the state-only change from that recipe, would require new replay/export and trainer work.

### Checkpoint inventory

The private Modal volume `smolvla-ur12e-models-1795877809` contains `/a4979fc-real-baseline-r1/weights` and `/a4979fc-synthetic-baseline-r1/weights`; each checkpoint directory also has a sibling `training.json`. The evaluation container mounts the volume read-only. The safety adapter is policy code, not a new checkpoint. Neither snapshot was published.

## Reproduction dataset comparison and seed sweep

The low-close descent cap is closed: it did not remove the four paired washer-over-hole stops and lowered the paired points. All new comparisons keep the production prefix-8 adapter and enforce protective stops.

| Fit data | Episodes / frames | Frames per episode: p25 / median / p75 (min–max) | Accepted task mix |
|---|---:|---:|---|
| Historical synthetic receipts | 43 / 19,358 | 415 / 447 / 477 (377–596) | 12 washer-over-bore + nut, 12 washer-on-standing-bolt + nut, 12 two-nut, 6 stand-bolt + nut, 1 insertion-with-decoy + nut |
| Enforced reproduction | 39 / 17,108 | 407 / 442 / 462 (377–523) | Same three 12-episode families; 3 stand-bolt + nut, 0 decoy. Twelve variants: four seeds per variant in the three main families, one seed per standing-bolt variant. |
| Early independent pilot | 120 / 28,359 | 176 / 183 / 196.5 (164–867) | 45 M24 bolt → tray, 35 M30 nut → tray, 20 M16 bolt → bore, 20 M36 nut → hex |
| Revised independent pilot | 200 / 59,329 | 157 / 232 / 359.75 (130–944) | 29 M24 bolt → tray, 30 small washer → tray, 18/16/12 M16/M24/M30 bolt → bore, 27/27 M30/M36 nut → hex, 12 M33 washer → M24 bore, 17 washer-to-tray then M30 nut-to-hex, 6 deliberate grasp misses, 6 deliberate alignment misses |

The episode lengths use the original conversion receipt, enforced collection receipt, 120-demo manifest, and revised pilot generation logs reconciled to the 200-demo export (replace alignment seed 66004 with 66362; all 11 quotas and 59,329 frames match). Retained training seeds were 25000–25003, 61000–61934 and 62000–66362 respectively (observed bounds, not contiguous membership). Neither 9000–9003 nor 9100–9103 appears in training. The reproduction retains every successful official rollout; four of 43 attempts stopped, and the other frame counts match the historical receipts. The 120-demo expert ran without perturbation and kept 120 replay-verified episodes from 172 attempts (22 stops, all on M16 insertion); the 200-demo expert used nominal-plus-DART submission (2.5 mrad Gaussian joint noise before the command guard), accepted 200/405 and excluded 94 TCP-force stops, with deliberate recovery in 12 retained episodes. Acceptance is measured on different tasks and is not an expert-quality ranking.

| Recorded training actions | Arm RMS (mrad) | Across-frame joint standard deviations (mrad, arm order) | Mean gripper target | Close and release |
|---|---:|---|---:|---|
| Enforced reproduction, all 17,108 rows | 7.62 | 7.78 / 9.01 / 5.90 / 9.06 / 0.14 / 9.20 | 0.412 | Median first close 91, last reopen 434; 39/39 episodes have multiple closes |
| 120-demo pilot, only recoverable eight-tray-episode export (1,468 rows) | 10.11 | 8.87 / 10.79 / 3.80 / 12.10 / 0.02 / 14.64 | 0.412 | Median first close 66, last reopen 173.5; 0/8 have multiple closes |
| Revised 200-demo fit, checkpoint normalizer (59,329 labels) | 12.73 | 9.40 / 12.86 / 9.08 / 17.18 / 8.57 / 16.02 | 0.320 | Gripper median 0, 90th percentile approximately 1; episode timing not recoverable from aggregate stats |

Here close means an absolute commanded opening below 0.5; reopen means crossing back above that boundary, with zero-based row indices. No checked row in the 39 or eight-episode slice was within 0.1 mrad of the 50 mrad limit on any arm axis; the 200-demo normalizer reaches that limit and its wrist-1 1st percentile is −50 mrad. The 43 historical actions, full 120-demo action file, and row-level 200-demo final export were not available in personal storage; the 120 action numbers are a tray-only slice, not estimates of the entire pilot. The 200 aggregate describes the labels actually normalized by the fit, not a reconstructed dispatch trace. The different controllers, action amplitudes, and training mixes are confounded.

| Official task | Nearest 43/39-demo training operation (not the benchmark setup) | Nearest 120 / 200 operations | Task points: 120 historical / 200 enforced / 39 enforced |
|---|---|---|---:|
| Public bolt to tray | Stand M16/M24/M30 bolt, or place an M24 nut in the tray | M24 bolt and M30 nut / M24 bolt and small washer to tray (benchmark variants use M30 bolt or M33 washer) | 0.025 / 0 / 0.152 |
| Public bolt and nut to fixture | One original decoy insertion plus nut; dropped under enforcement | M16 bore only / M16 bore and M30 hex as **separate** tasks, or washer then nut | 0 / 0.111 / 0 |
| Mock M24 hole decoy | M16/M30 insert with decoy in pack; no accepted analogue in 39 | M16 insertion alone / M24 insertion alone | 0 / 0 / 0.108 |
| Mock M36 then M24 | Ordered variant with those nuts and alternative ordering/placement variants | M36 hex only / M36 and M30 hex separately, no M24 | 0 / 0 / 0.219 |
| Mock washer over hole | M33 over M24/M30 bore plus nut; mock uses M16 | None / M33 over M24 bore | 0 / 0 / 0 |
| Mock washer on standing bolt | M33 onto standing M30 bolt plus variable nut task | None / no washer-on-bolt operation | 0 / 0 / 0 |
| Mock bolt on washer | Washer-over-bore operation covered; the training pack's intended stack family had **zero** retained episodes | None / separate washer-over-bore and M30 insertion | 0 / 0.089 / 0.918 |
| Mock bolt standing tray | Three retained variants with a second nut goal | Tray transport without standing goal / same | 0 / 0 / 0 |

The historical 120 receipt used `measure`; the 200 and 39 point columns above are both enforced. The 39-demo fit's advantage is partial progress, not reliably completed skills: bolt-on-washer supplies **74% of its mock points** (almost all from two seeds) with no direct stack examples. It still scores zero on washer-on-standing-bolt despite that operation being represented, and stops on all four washer-over-hole repetitions. This argues against simple task overlap as a sufficient explanation. A testable hypothesis is that the higher density of multi-goal, multiple-grasp trajectories and smaller target-relative corrections lets the same recipe carry tool positioning and successive closes across mock operations; the shorter, single-part pilots primarily teach one close-and-place cycle. Fixed updates also give the 39-demo fit more exposure per labeled row: 3,500 updates × batch 8 amounts to approximately 1.64 / 0.99 / 0.47 passes over the 39 / 120 / 200 frames, before accounting for overlap between action windows. However, the gain concentrating in two repetitions also makes training variance a credible alternative. The data-change test adds only fresh seeds 25004–25005 from the pinned generator's washer-on-standing-bolt and two-nut families, retaining the 39 original examples, expert, adapter, fit seed and settings. This adds repetitions of represented operations without collecting more of the failed washer-over-hole direction. It tests whether that data addition helps; it does not separate task weighting from sample count.

**Seed variance.** Both fits used the same staged 39 episodes, 3,500 updates, batch 8, learning rate 0.0001, BF16, four loader workers and a 16-step action horizon. Each was benchmarked on 9000–9003 using the unchanged production adapter with prefix 8. We selected seed 2028 from the two additional fits **before** running it on 9100–9103; no other fit in the sweep was evaluated on the held-out set.

| Fit and official seed set | Public | Mock | Estimated weighted proxy | TCP-force stops | Completions |
|---|---:|---:|---:|---:|---:|
| Candidate-v2 (seed 2026), 9000–9003 | 0.075857 | 0.207562 | 0.174636 | 8/32 | 0/32 |
| Seed 2027, 9000–9003 | 0.000000 | 0.000000 | 0.000000 | 2/32 | 0/32 |
| Seed 2028, 9000–9003 | 0.000000 | 0.178040 | 0.133530 | 6/32 | 0/32 |
| Candidate-v2 (seed 2026), 9100–9103 | 0.019967 | 0.091087 | 0.073307 | 7/32 | 0/32 |
| Seed 2028, 9100–9103 | 0.168290 | 0.129397 | 0.139120 | 4/32 | 0/32 |

All eight task receipts per run reported `safety_stop: enforce`. Seed 2028 beat v2 on held-out points but not comparison points, so **candidate-v3 was not packaged**. The fixed-data scores spanned 0–0.174636 on comparison; this small sweep shows run-to-run sensitivity, not an isolated estimate of seed effects (A100 80 GB PCIe versus SXM and stochastic rollouts). Seeds 2027 and 2028 trained in 594.6 s and 358.2 s respectively, about **$0.93** estimated training-container compute combined before final copy/commit.

**Single data-mix fit.** All 12 added episodes completed under enforced collection, adding 5,170 frames. `a4979fc-synthetic-baseline-repro-mix-r1` trained on 51 episodes / 22,278 frames with seed 2026 and completed 3,500 updates in 372.9 s on A100 80 GB SXM (about **$0.37** estimated training-container compute). On the official enforced 9000–9003 comparison it scored **0.167151 public / 0.000000 mock / 0.041788 estimated weighted**, with **11 TCP-force stops** and **0/32 completions**. All points came from bolt-and-nut-to-fixture; the added examples did not improve the two targeted mock tasks. This augmentation did not beat v2 and was not evaluated on held-out seeds. Its one fit does not rule out benefits from broader matched-expert data.

All new jobs used `oparaugunna`; the four benchmark runs consumed **8,770 A10 scoring-worker seconds**. The separate weights tags are the reproduction tag suffixed with `-seed2027` and `-seed2028`, plus the mix tag above, on `smolvla-ur12e-models-1795877809`. Benchmark receipts, collection outcomes, and fit receipts are preserved under `~/smolvla-abs-shared-audit/`. Candidate-v2 remains unchanged; no new package was published, submitted, or merged.

## Candidate-v2 versus v3 enforced tie-break

Seed 2028 was packaged separately as `smolvla-ur12e-models-1795877809:/candidate-v3` in `oparaugunna`, with the offline package self-test reporting `10 passed · 0 skipped · 0 notes`, `ALL PASS`. The package includes the inference code, checksums, prior receipts and a `weights/` directory mountable at `/weights`. Policy, safety and data module hashes matched the v2 package. The original v2 package was retained; nothing was published, submitted or merged.

Both checkpoints ran the official scorer on previously unused seeds **9200–9207** (8 tasks × 8 repetitions each) with the unchanged production prefix-8 adapter. Every task receipt had `safety_stop: enforce`. The fresh rolls used neither training seeds nor the earlier comparison or held-out seeds.

| Official set | Candidate | Public | Mock | Estimated weighted proxy | TCP-force stops | Completions |
|---|---|---:|---:|---:|---:|---:|
| 9000–9003 | v2 | 0.075857 | 0.207562 | 0.174636 | 8/32 | 0/32 |
| 9000–9003 | v3 | 0.000000 | 0.178040 | 0.133530 | 6/32 | 0/32 |
| 9100–9103 | v2 | 0.019967 | 0.091087 | 0.073307 | 7/32 | 0/32 |
| 9100–9103 | v3 | 0.168290 | 0.129397 | 0.139120 | 4/32 | 0/32 |
| 9200–9207 | v2 | 0.126519 | 0.112318 | 0.115868 | 20/64 | 0/64 |
| 9200–9207 | v3 | 0.072825 | 0.115522 | 0.104848 | 10/64 | 0/64 |
| Pooled | v2 | 0.087216 | 0.130821 | 0.119920 | 35/128 | 0/128 |
| Pooled | v3 | 0.078485 | 0.134620 | 0.120587 | 20/128 | 0/128 |

The paired percentile bootstrap used 100,000 draws, resampling matched scene seeds with replacement and keeping all eight tasks and both candidates together within each seed. The pooled bootstrap preserves the three sets' 4/4/8 seed counts. Pooled means weight repetitions equally within each task (the 64-rep set contributes half), then weight public 25% and mock 75%. The fresh weighted difference (v3 − v2) was **−0.011021**, 95% CI **[−0.081146, +0.055654]**; the pooled difference was **+0.000667**, 95% CI **[−0.060777, +0.063868]**. The earlier set differences were −0.041105 [−0.220195, +0.137984] on 9000–9003 and +0.065813 [−0.014197, +0.162863] on 9100–9103. These intervals quantify variability across paired scenes, not across fresh model fits; the pooled comparison also includes the set that selected seed 2028.

**Recommend candidate-v3 for fewer stops, not a proven points advantage:** 20/128 versus 35/128 pooled, and 10/64 versus 20/64 on the fresh set. Neither candidate completed a task. The two fresh receipts and bootstrap output are preserved in `~/smolvla-abs-shared-audit/` as `candidate-v{2,3}-enforced-9200-9207-r1.json` and `candidate-v2-v3-pooled-r1.json`.

## Final improvement screen

Both weight soups averaged the specified final fits uniformly in FP32 before casting back to the saved dtype. The three-way soup used seeds 2026/2027/2028; the pair used 2026/2028. The source snapshots matched on config and processor files. Both soup policies passed offline self-test.

The original 2028 fit did not save intermediates. A replay of the pinned recipe on A100-SXM4-80GB saved steps 1,750 and 2,625 under a separate tag; **all final model tensors matched the original v3 exactly**, enabling the two recovered snapshots to be screened. Existing weights and packages were not overwritten.

| Official 9200–9207 screen | Public | Mock | Estimated weighted proxy | TCP-force stops | Completions |
|---|---:|---:|---:|---:|---:|
| Candidate-v3 (prior tie-break) | 0.072825 | 0.115522 | **0.104848** | 10/64 | 0/64 |
| Three-fit soup | 0.000000 | 0.009878 | 0.007408 | 17/64 | 0/64 |
| v2 + 2028 soup | 0.000000 | 0.088193 | 0.066145 | 19/64 | 0/64 |
| Recovered 2028, step 1,750 | 0.081921 | 0.020488 | 0.035847 | **5/64** | 0/64 |
| Recovered 2028, step 2,625 | 0.000000 | 0.028115 | 0.021086 | 38/64 | 0/64 |

All new runs used the official scorer in `oparaugunna`; every receipt reported enforced stops, prefix 8, and 8 tasks × 8 repetitions. The screen required strictly fewer stops and no weighted-point loss against v3. Step 1,750 halved stops but lost 0.069001 weighted points; the other variants lost points and increased stops. **No variant qualified**, so 9300–9307 remains unused, no confirmation CI was computed, and candidate-v4 was not packaged. Keep candidate-v3. Four screens used 15,011 GPU worker-seconds; replay training took 553.4 s (about $0.55 estimated training-container compute). The screen receipts, replay receipt, and summary `candidate-v3-weight-soup-screen-summary-r1.json` are in `~/smolvla-abs-shared-audit/`.

## Submission handoff (team approval required)

- **Private package:** `oparaugunna` → `smolvla-ur12e-models-1795877809:/candidate-v3`. Download a read-only copy from the personal Modal workspace. Verify `package.json` checksums and retain the receipts and `selftest.log` privately. Candidate-v2 is the preserved fallback.
- **Public starter repo, only after approval:** use the package's `repo/` as the root of a clean, starter-layout GitHub repository. Keep `manifest.json`, `smolvla/{policy,safety,data}.py`, `scripts/` and `rc_sdk/` in place. Do not publish the research branch, weights, benchmark receipts or local credentials. The manifest is `{"contract":"v0","schema_version":3,"entry_point":"smolvla.policy:UR12eSmolVLA"}`.
- **Public weights, only after approval:** check redistribution licenses for the pinned pretrained model and tokenizer, include license and attribution files, and use one public, ungated Hugging Face model repo. Upload the **contents** of `weights/` at the Hub repo root (not a nested `weights/` folder). This includes `model.safetensors`, `config.json`, `inference.json`, both processors and stats, and the tokenizer/VLM assets. Judging mounts that exact snapshot read-only at `/weights`.

```sh
# PACKAGE: absolute path to the downloaded private package.
cd "$PACKAGE/repo"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 scripts/selftest.py --weights "$PACKAGE/weights"

# Approval-only publication; authenticate interactively with the HF CLI.
hf auth login
hf upload "$HF_MODEL_ID" "$PACKAGE/weights" .
# Use the full, approved Hub commit SHA returned by the upload.
hf download "$HF_MODEL_ID" --revision "$HF_SHA" --local-dir /path/to/verified-snapshot
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 scripts/selftest.py --weights /path/to/verified-snapshot
```

Both self-tests must end in `ALL PASS` in the published policy environment with no judged-time installs. Keep the approved public code commit and Hub SHA pinned and accessible until results are final; only the team should enter those revisions in EngineExchange. **Risks:** no demonstrated benchmark completions, residual TCP-force stops, sensitivity to both fit and scene seeds, a weighted mock proxy rather than a hidden leaderboard score, and no real-arm validation. Self-test checks offline load and action contract, not task success or contact safety in the real world.

## Research references

- [SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics](https://arxiv.org/abs/2506.01844) (2025): pretrained backbone and action expert used here; its reported performance does not transfer automatically to target-relative UR12e control.
- [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT)](https://arxiv.org/abs/2304.13705) (2023): action chunking reduces prediction frequency but open-loop execution trades feedback for throughput; temporal ensembling is a separate design not tested here.
- [DART: Noise Injection for Robust Imitation Learning](https://arxiv.org/abs/1703.09327) (2017): targeted disturbances can expose recovery states when an expert can label corrective commands.
- [MimicGen: A Data Generation System for Scalable Robot Learning using Human Demonstrations](https://arxiv.org/abs/2310.17596) (2023): using transformed demonstrations to expand object and pose coverage is attractive once label and safety validation are in place.
- [VIMA: General Robot Manipulation with Multimodal Prompts](https://arxiv.org/abs/2210.03094) (2022): visual task prompts motivate a separate goal-image conditioning experiment.
- [Learning to Reach Goals via Iterated Supervised Learning (GCSL)](https://arxiv.org/abs/1912.06088) (2019): goal-conditioned imitation and hindsight relabeling; an achieved observation is not automatically interchangeable with a fixed, reset-pose competition goal image.
