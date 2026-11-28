# Independent BC dataset audit

**Neither inspected release qualifies as a full-rate, no-DART paired tray dataset.** The RL-ground-zero LeRobot export has synchronized native-size video and measured-state supervision. The Deep Research export has pre-action object poses and guarded command supervision, but its saved trajectories omit ticks and executed commands.

## Evidence and sampling

| Source | Material inspected directly | Sampling limits |
|---|---|---|
| RL-ground-zero, private Modal volume `zeroshot-lerobot-demos`, tag `zip-a4979fc-h100-shared-baseline` | 458 shard reports, parquet and six decoded MP4 streams for `train_m24b_tray` and `train_m36n_hex_m36`, seeds 40000–40001 in each. Historical generator at `2069ce5`, current loader and collector at `03c624c`. | Four trajectories for frame-level tests. Counts below describe available shard receipts. The two salvaged merge metadata files inspected both declare zero episodes despite containing data files. |
| Deep Research, private Modal volume `zeroshot-eval-artifacts`, tag `recorder-v2/a4979fc-recorder-v2-pilot-r2` | Collection card with 18 task receipts. First listed NPZ from each of the 15 nonempty tasks, 5,904 rows. Writer, training loader and inference code at `19b0714`. | Deterministic sample across tasks, not an episode-frequency-weighted estimate. No public tray task in this release. |
| Independent replay check | Four existing action-representation shards, two bolts and two washers. All 735 ticks tested on the supplied a4979fc engine. | These traces include DART. They validate the action interface and timing and are excluded from the proposed clean training split. See [replay results](bc_learnability_experiments.md) and the [private volume manifest](independent_bc_replay_manifest.json). |

## Engine, labels and timing

The team archive identifies engine `a4979fcf6edbb147c6e76ac9f7c1f22112e00589`. Hashing its arm-limits and tabletop source in RL collector order reproduces the sample receipt digest `79d453b23a6512c583264fb303a380aec146df7833302799e2138fbce1944152`. That digest covers two modules. In this engine the box, J1/J3 and 0.6 m/s flange limits always apply. Force, momentum and power can additionally terminate a repetition under `RC_SAFETY_STOP=enforce`. The historical RL launch script inherits the engine default absent an override. The Deep Research launcher explicitly selects `measure`. Neither release certifies collection with the additional trips enabled.

The engine adds the submitted increment to its **previous commanded target**, applies range and speed limits, then advances the physical servo. Measured velocity and the gap between the target and the actual joint affect the result. On bolt 50004 and washer 50005 the target chain and measured-state chain matched exactly at every boundary. Actual target increments matched submitted commands within 2.3e−16 rad, while measured displacements differed from the commands by up to 14.48 and 13.82 mrad.

| Check | RL-ground-zero | Deep Research v2 |
|---|---|---|
| Arm label | The expert previews a guarded clean step on copied physics data. The shard saves the predicted next **absolute measured** joints. The loader subtracts the current measured joints and divides by 0.05 rad. Neither exact command stream nor target history is in the parquet. | `acts` saves the guarded clean delta in float32 before noise and execution. No executed delta, target history, velocity or clean-next column. |
| Temporal alignment | The callback fires after stepping and receives the preceding raw observation. Within-episode timestamps advanced by 50 ms on all 748 adjacent pairs. Clean-next labels equaled actual next joints on 46/324 bolt and 73/424 nut transitions. Mean absolute discrepancies were 1.185 and 1.086 mrad per joint. | Captures current images, measured joints, poses and phase before dispatch. Sampled step IDs had 97 gaps spanning 820 missing internal ticks, up to 42 in one gap. All sampled chunk-start masks matched the discontinuities. Trailing dropped idle ticks cannot be counted from adjacent pairs. |
| Cameras | Wrist, left and right decoded at 640×360. Each video PTS matched its frame index divided by 20, including the second episode in each video. This verifies the stored clock and frame counts. Source shows the three views come from one pre-action state. | All views rendered on the same simulation state at 256×144, concatenated wrist/left/right. Goal triplets are resized to the same dimensions. |
| Inputs at training and inference | LeRobot loader resizes each view to 96×54, subtracts HOME from joints, and encodes six instruction keywords. The merged loader does not consume goal images. Historical trainer mixes 15% real data by default. | v2-aware loader resizes to 96×54, masks action chunks across gaps, and aligns goals by episode ID for goal architectures. Plain BC uses current views and the same six keywords. Inference decodes JPEG, resizes bilinearly, rescales normalized arm outputs by 0.05, thresholds grip at 0.5 and normally applies the motion guard. |
| Gripper | Command 0 closed, 1 open. Observed opening is a separate scalar. First close ticks were 55/57 on bolt and 54/55 on nut. | Same convention. 31 open-to-close transitions among sampled retained rows. The idle cap preserves transition commands but removes some dwell time. |
| Noise and corrective supervision | Independent per-joint Gaussian requests with 2.5 mrad SD before clipping and safety projection, all moving steps, no noise on holds or grip. Sample receipts report realized RMS 2.23–2.35 mrad. Clean labels describe a one-step counterfactual from the actual perturbed state. | Transit-only 1.5 mrad SD before guarding, excluding holds. Clean and noisy guarded commands are computed from the current state. The archive lacks the executed stream needed to verify realized perturbations. Neither dataset establishes recovery from learner-induced misses. |

## Balance and selection

RL receipts contain **916 successes from 1,414 attempts**, 415 ordinary failures and 83 safety-blocked attempts. A blocked preview means the planner could not find a safe next command. The reports contain 23 variants with 38–40 accepted episodes apiece, but only 135 unique numeric seeds. Accepted room counts are office 363, real cell 214, industrial bay 178 and workshop 161. The four video episodes sampled all start in industrial bay. The loader holds out episodes, so variants and numeric seeds can recur across its internal split. This split does not test unseen task compositions. The dataset lacks measured object poses needed to quantify the realized RL pose distribution from these shards.

Deep Research retained **157/355 attempts**, with 197 failures and one protective stop. Stand retained 34/53, washer-hole 34/34, washer-bolt 33/34, stack 11/87, insert-decoy 12/114 and multi-nut 33/33. Three compositions contributed zero successes. Retention reduced 73,629 successful-trajectory ticks to 64,349 rows. Idle ticks fell from 17,599 to 8,319. The definition uses an unchanged grip and maximum absolute clean arm command ≤1 mrad. Training on accepted episodes selects for manageable starting states and removes failed corrective trajectories.

| Sample-level distribution | Finding |
|---|---|
| v2 phase counts | Hover 1,156, descend 496, close 186, lift 504, carry 2,027, lower 652, insert 406, release 191, retreat 280 and settle 6. |
| v2 initial object states | Among non-clutter objects, 30 lying, five standing and one leaning. Initial XYZ ranged from (0.590, −0.527, 0.002) to (0.878, −0.181, 0.059) m. |
| Arm magnitude | Median / P95 maximum absolute arm coordinate per row in mrad: v2 guarded commands 16.30 / 30.85, RL bolt measured labels 17.39 / 45.08, RL nut measured labels 6.58 / 30.51. These use different action definitions. |
| RL low-motion rows | 15/326 bolt and 61/426 nut rows with unchanged grip and maximum measured-label magnitude ≤1 mrad. No phase labels accompany these videos. |

![Wrist, left and right views at the first close command in three sampled episodes](independent_bc_frames.jpg)

The bolt and nut rows illustrate different parts at the same numeric seed, with a similar room and fixture. The wrist view resolves the fastener at closure. Side views show the fixture and approach context. All three columns have been resized for display.

## Seed separation and reproducibility

Verified RL retained seeds span 40000–41901 in the historical 40000–41999 allocation. Recorder v2 uses 60000–60683. These exclude benchmark 0–3 and 9000–9003. The paired replay specimens are from the existing 50000-series training allocation. Distinct seeds do not guarantee held-out task semantics. No final benchmark seed was rolled out for this audit.

Run `tools/independent_bc/audit.py SAMPLES --examples frames.jpg` with NumPy, Pillow, PyAV and PyArrow. Under `SAMPLES/v2`, place the card and first listed shard per nonempty task. Under `SAMPLES/rl/shards`, preserve the report paths and the two sampled shard datasets. The script verifies step-gap markers, timestamps and video clocks and emits the counts above as JSON.
