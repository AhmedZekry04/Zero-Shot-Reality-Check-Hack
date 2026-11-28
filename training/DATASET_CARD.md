# Reality Check synthetic fastener demonstrations

## What this data is

These are independent MuJoCo trajectories. No real episode, image, action, or
object trajectory is read by the collector. The real episodes are loaded only
by the downstream trainer. The synthetic expert may read true part and fixture
poses during collection; these are not inputs to the deployed policy.

The historical LeRobot run uses the a4979fc engine
(`a4979fcf6edbb147c6e76ac9f7c1f22112e00589`), policy code at `7aa79b8` and
collection code at `2069ce5` on `RL-ground-zero`. The 60b22ac pack
(`60b22acaa2deda6b93b18d8af04e178f62a7c561`) has byte-identical engine code and
the same safety rules; its engine is now the local Modal default. The recorder
stores a separate content digest of the engine safety and tabletop modules in
`engine_revision.txt`.

| Allocation | Seeds (half-open) | Location |
|---|---|---|
| Historical LeRobot H100 baseline, verified partial merge | `[40000, 42000)` | `modal://zeroshot-lerobot-demos/zip-a4979fc-h100-shared-baseline/salvaged/merged-fast` |
| Pack2 exact-command production | `[30000, 40000)` | `modal://zeroshot-lerobot-demos/pack2-exact-production-5k-a19708c/` (workspace `zeroshot`) |
| Held-out, never collect for training | `[0, 4)`, `[9000, 9004)` | Evaluation only |

The historical range is an attempt budget, not a list of accepted seeds. The
accepted seed for each row is recorded per episode in `dart_provenance.json`;
uniqueness is by `(variant, seed)`. Do not use the overlapping legacy
`[20000, 21200)` allocation for new generation.

## Tasks and randomization

`training/tasks.json` is a hand-authored public task pack, not a reconstruction
of the hidden tasks. The engine parser validates legal geometry and fits.
There are 23 variants: 4 legal bolt/bore pairs, 6 legal nut/pocket pairs, 7
part-to-tray variants, 3 washer-to-bore tasks, 1 washer-to-bolt task, and 2
ordered sequences of two and three placements. Named part instances refer to
the exact kit asset IDs. Ordered goals are listed in the execution order.
Instructions are selected from phrase pools, including size and conditional
`nearest:<part>:tray` or `nearest:<part>:robot` wording when that descriptor is
true in the sampled layout. Example:

```json
{"part":"small_bolt","seat":"bore_m16"}
```

Unless a task fixes the pose, bolt weights are lying:standing:leaning 5:2:2
and nut weights are lying:on-edge 7:3. Washer starts are flat, and the washer
stacking task fixes the supporting bolt standing. Per-instance XY jitter is
±2.5 cm per axis; yaw is ±120° for bolts and ±180° for nuts and washers. Ordered
tasks also enable spawn swapping. `training/wide.json` sets:

| Variable | Distribution / range |
|---|---|
| Left and right camera | Uniform ±3 cm and ±3° per axis; wrist follows the arm |
| Fixture | Uniform ±8 cm per XY axis and ±30° yaw; reject collisions and unreachable layouts |
| Room and sky | Workshop, office, industrial bay, real cell; uniform by seed; four sky quarter-turns |
| Directional light | Azimuth ±65° from nominal; elevation 38–85°; intensity 0.60–1.35×; temperature 3,800–8,000 K |
| Ambient | 0.75–1.25× |
| Table | Per-channel tint multiplier 1 ± 0.12; existing table texture is not swapped |
| Fixture and parts | Shared base shade 1 ± 0.08 plus per-channel tint ±0.08/3 |
| Clutter | 0–4 non-touching bodies, from the kit or optional SimReady distractors; distractors never replace task objects |

Wall appearance changes with the room assets. JPEG, blur, and sensor noise are
**training-only**, not applied by the dataset generator. H.264 video encoding
is separate from these augmentations.

## Expert, safety, and labels

`policy/skills.py::Expert` uses `part_pose()` and `bolt_points()`. A lying bolt
is picked across its shank; a standing or leaning bolt is approached using the
direction of its head-to-tip axis. A nut uses the closest of the opposing
hex-flat pairs and an edge-standing nut can be staged, reoriented and
regrasped. Washers are pinched flat and threaded onto compatible seats or
bolts. Placement waypoints align the part and seat frames, lower toward the
target, release, and retract. For ordered tasks an unsatisfied predecessor
blocks advancement.

The expert computes palm FK and the six arm columns of the MuJoCo site
Jacobian. A damped least-squares step solves the position and orientation
error; waypoints advance toward pose targets at a bounded rate while keeping
the negative-elbow branch. New collection code uses the shared
`305d632` `safe_branch_ik` path checker, which tests full-arm margin and J1/J3
limits, using alternate wrist yaws if needed. The historic rollout used the
previous constrained IK but the same physics safety preview. The 60b22ac
layout filter also samples all arm origins along a nominal HOME-to-approach
path: checking only the palm at the endpoint can miss a wrist-2 box exit near
a side edge. This filter does not replace execution checking.

The box applies to all UR origins through `tool0`, not the fingers:
`z ≥ -0.20 m`, `-0.60 ≤ y ≤ 0.45 m`, `-0.50 ≤ x ≤ 0.95 m`.
J1 is limited to HOME ±90° (approximately -258° to -78°) and J3 to -160° to -30°.
The ±0.05 rad action clamp is insufficient to keep flange speed below
0.6 m/s at full reach. `safe_step` previews the ten 5 ms physics substeps of
each 50 ms control interval; it tries scaled/brake candidates before giving up.
Force, momentum and power are measured, not termination criteria.

For the historical LeRobot batch, the clean target and the executed action
are different quantities. In simplified form:

```python
rng = np.random.default_rng(np.random.SeedSequence([seed, 7919]))
clean_delta, q_clean_next = safe_step(planned_delta, gripper_target)
noisy_request = np.clip(planned_delta + rng.normal(0, 0.05, 6) * 0.05, -0.05, 0.05)
sent_delta, _ = safe_step(noisy_request, gripper_target)
label = np.r_[q_clean_next, gripper_target]
```

This is the moving-step case at default noise: independent Gaussian noise has
pre-clipping standard deviation 0.0025 rad per joint. Holds have no injected
noise and the gripper is not perturbed. Both calculations start from the same
current measured state on the noisy trajectory. The clean label is the
**counterfactual next measured absolute pose** predicted by a copied clean
servo step, not the noisy next observation, raw planned delta, or exact
submitted command. The action is paired with the observation **before** the
50 ms step. The seventh coordinate is the **absolute gripper opening
command**, 0 closed to 1 open; the seventh coordinate of observation state
is the measured opening. The realized RMS clean-vs-executed delta is recorded.

## Dataset and Modal generation

LeRobot v3 contains `observation.state` (7), `observation.velocity` (6),
`action` (7), `next.done`, task/index/timestamp bookkeeping, and wrist, left,
right 640×360 RGB at **20 Hz**. Observations and action labels are aligned to
the same control tick. Shards store parquet and MP4, `report.json` with all
outcomes, and separate observation/goal sample PNGs. The engine captures goal
views from `HOME_Q`, with the episode's target layout and randomized scene;
the goal captures are not additional observation channels. The merged
LeRobot dataset contains accepted episode provenance and engine digest, not
all per-shard sample PNGs.

`tools/generate_demos.py` first screens headlessly and then repeats each
accepted seed with rendering and the same DART stream. Divergent success or
frame count is an error. Failed/rejected layouts and safety-blocked motion are
not kept. A `protective_stop` loses the episode even if it occurs during
rendered replay; the buffer is cleared and the reason is counted. A
`safety_blocked` result means no safe command was found and is not an engine
protective stop.

`tools/modal_demos.py` uploads the source and pinned runtime, uses
`gpu="H100"`, a 32-CPU/64-GiB container, and spawns up to 48 independent
processes, each with its own MuJoCo model and NVIDIA EGL context. Seed stripes
are disjoint within each variant and cap successes independently. The
historical target was 44 successful episodes per variant (1,012 total).
Workers commit shards to the Modal Volume. Merge verifies one engine digest
and non-overlapping variant/seed pairs. The H100 packing sweep measured
241.8 / 334.9 / 379.5 / 388.3 successes/GPU-hour at 8 / 16 / 32 / 48
processes. At 48 it sampled 54.6% mean and 100% peak GPU utilization. These
numbers come from the small sweep, not the full 23-variant run; at the
measured packing rate the compute estimate was $15.38 per 1,000 successes
before queueing or retries. The workspace concurrency ceiling was not verified.

**Verified historical partial merge:** 458 complete shards yielded 916
episodes and 287,541 frames (20,094,681,942 bytes). The completed shard
reports include 1,414 attempts: 916 successes (64.8%), 415 failures,
83 safety-blocked, and no logged protective stops. The H100 run logged GPU
XID faults and did not reach its 1,012-episode quota. There are 38 episodes
each for `train_m24n_hex_m24` and `train_m24n_hex_m30` and 40 for each of
the other 21 variants. Room counts are 178 industrial bay, 363 office, 214
real cell, and 161 workshop. Retained seeds span 40000–41901.

Readback matched the real LeRobot feature keys, names, shapes, and dtypes,
and verified one terminal frame for each of the 916 episodes, with no
protective-stop provenance. The machine-readable `merge-fast-report.json`
is alongside `merged-fast` under `salvaged/` on the Volume. This is not the
new production allocation or an exact-command export.

The [historical subset manifest](historical-lerobot-subset/manifest.json) describes
87 complete episodes and 14,993 frames across all 23 variants, totaling
989,569,660 bytes including the manifest. The subset is available at
`modal://zeroshot-lerobot-demos/zip-a4979fc-h100-shared-baseline/salvaged/subset-1000000000`.
Readback verified every terminal marker and the success provenance.
Use `git lfs pull --include="training/historical-lerobot-subset/**"` to fetch
the video and Parquet objects for this subset.

## Exact-command pilot

The pack2 pilot `modal://zeroshot-lerobot-demos/pack2-h100-exact-pilot-aa22802`
used generator commit `aa2280269d4ba6a67034930a303a7cbd485279e2` and
the shared expert file from that commit. It used the half-open seed allocation
`[30000,39000)`, with disjoint seed stripes within each variant. The completed
shard reports count 299 successes (13 per variant), 115 failures, six safety
blocks, and no protective stops across 420 attempts. They report 98,972
dense LeRobot frames and 92,207 retained recorder-v2 frames.

The merge wrote `/merged` (6,832,822,119 bytes) and `/recorder-v2` under the
pilot path, with `merge-report.json` alongside them. Retained seeds span
30000–37717. Readback checked all 299 terminal markers, the LeRobot feature
schema, the pack2 engine digest, and the recorder-v2 receipts and archive
presence.

| Family | Kept / attempted |
| --- | ---: |
| Bolt to bore | 52 / 68 |
| Nut to pocket | 78 / 108 |
| Tray | 91 / 95 |
| Washer to bore | 39 / 42 |
| Washer on bolt | 13 / 13 |
| Ordered sequences | 26 / 94 |

Four packed GPU workers completed in 0.7064 aggregate active GPU-hours:
423.3 successes/GPU-hour. Modal provisioned one H100 and three H200s for
the H100 request; this is a mixed-GPU rate. The H100 worker ran 48 processes,
reported 406.7 successes/GPU-hour, and averaged 73.1% sampled GPU utilization.
The pilot is not a 5,000-episode production collection.

## Verified pack2 production collection

In the `zeroshot` workspace, open the `zeroshot-lerobot-demos` Volume at
`pack2-exact-production-5k-a19708c/`:

| Export or manifest | Relative path | Contents |
|---|---|---|
| LeRobot v3 | `merged/` | 5,000 episodes, 1,606,876 frames at 20 Hz, 112,816,287,344 bytes |
| Recorder v2 | `recorder-v2/` | 5,000 NPZ archives, 1,494,376 retained frames, 300,177,746,987 bytes |
| Merge and verification reports | `merge-report.json`, `verification-report.json` | Quotas, retained shard outcomes, workspace split, schema/timing check and replay result |
| Episode and recorder manifests | `merged/dart_provenance.json`, `recorder-v2/dataset.json` | Per-episode seed/workspace and DART metadata; recorder schema, archive paths and task receipts |

The generator and shared expert were pinned to
`a19708c04bbb2b2a4d84534ecc5d8756eed3ded3` on `RL-ground-zero`
(`policy/skills.py` blob `d1deff7a414fd940d888a41824c1d5a5b7ce0a0e`).
The pack2 engine source revision was `60b22acaa2deda6b93b18d8af04e178f62a7c561`;
the verified content digest was `79d453b23a6512c583264fb303a380aec146df7833302799e2138fbce1944152`.

| Source workspace | Seed bands of selected shards (half-open) | Kept / attempts | Failures | Safety blocks | Protective stops |
|---|---|---:|---:|---:|---:|
| `zeroshot` | `[31400,32500)`, `[37800,39000)` | 2,174 / 3,426 | 1,134 | 118 | 0 |
| `ahmedzekry04` | `[32700,33700)`, `[33900,34000)`, `[34000,35000)`, `[35200,36400)`, `[36500,37700)` | 2,826 / 3,615 | 747 | 42 | 0 |
| Total | Retained seeds 31403–38955 | 5,000 / 7,041 (71.0%) | 1,881 | 160 | 0 |

The second workspace collected at
`modal://zeroshot-lerobot-demos/pack2-ws2-exact-production-5k-a19708c/`;
selected shards were copied to `ws2-import/shards/` under the primary run.
The merge checked that selected attempts use no pilot or evaluation seeds,
that the two workspaces have disjoint seed sets, and that every
`(variant, seed)` pair is unique. Counts cover the 988 selected complete
shards, not canceled, superseded, or incomplete shards. GPU context faults
and quota shortfalls were handled by replacing incomplete work or topping up
with unused seeds, not by changing the expert. The recorder card's
`quota` sums assigned stripe caps (5,004 across the selected shards);
the `kept` counts below are the actual production quotas met.

| Family | Kept / attempts | Variants with 218 episodes | Variants with 217 episodes |
|---|---:|---|---|
| Bolt to bore | 870 / 1,265 | `train_m16b_bore_m16`, `train_m24b_bore_m24` | `train_m24b_bore_m30`, `train_m30b_bore_m30` |
| Nut to pocket | 1,304 / 2,161 | `train_m24n_hex_m24`, `train_m24n_hex_m30` | `train_m24n_hex_m36`, `train_m30n_hex_m30`, `train_m30n_hex_m36`, `train_m36n_hex_m36` |
| Tray | 1,522 / 1,609 | `train_m16b_tray`, `train_m24b_tray`, `train_m24n_tray` | `train_m30b_tray`, `train_m30n_tray`, `train_m33w_tray`, `train_m36n_tray` |
| Washer to bore | 652 / 684 | `train_m33w_bore_m16` | `train_m33w_bore_m24`, `train_m33w_bore_m30` |
| Washer on bolt | 217 / 223 | — | `train_washer_on_bolt` |
| Ordered sequences | 435 / 1,099 | `train_nut_bolt_then_tray` | `train_small_bolt_then_nut` |

Bulk workers requested H100, 32 CPUs and 64 GiB per container and used
48 EGL processes; Modal assigned both H100 and H200. Across the 22 completed
48-process packs with logged metrics, successful throughput ranged from
334.0 to 974.9 episodes per active GPU-hour (including completed work not
selected for the merge), with 77.9–92.1% mean and 100% peak sampled GPU use
per pack. Fully loaded containers sampled roughly 46–48 effective CPU
cores and typically used 14–18 GiB VRAM. The container cap rose from 20 to
50 for recovery. Smaller sequence repair packs traded GPU utilization for
parallelism on the last few quota deficits; the provider concurrency
ceiling was not established.

Readback checked every terminal marker and frame timestamp, all 23 variant
quotas, HOME goal capture provenance, the engine revision, the DART seed
and noise settings, and all 5,000 recorder archive paths. All 12 base
features match real v3.0 in key, shape, dtype and names. The only additional
LeRobot features are the three command fields below. Open-loop replay of
`train_m33w_bore_m16`, seed 34000, used all 317 submitted commands, including
15 rows omitted by the recorder's idle filter. It succeeded with the same
joint trajectory and final state hash. The replay also checked agreement of
the measured and exact-command labels across formats at retained steps.

No new dataset binaries were uploaded to GitHub: remaining Git LFS
capacity could not be confirmed (the billing API returned HTTP 403).
The historical LFS subset is unchanged and is not an exact-command
training substitute.

## Real mix and recorder v2

`tools/train_lerobot_bc.py` holds out whole episodes, mixes 10–20% real
examples per batch (default 15%), and converts arm labels with
`action[:6] - observation.state[:6]`, leaving the gripper command absolute.
`tools/train_augment.py` applies Gaussian blur (35%, radius 0.2–1.4 px), JPEG
(50%, quality 55–95), and Gaussian RGB noise (50%, draw sigma 1–7) during
training only. A held-out task/scene evaluation is still needed to establish
training effectiveness. The organizers describe 93 real episodes in pack
60b22ac. The published Hugging Face `v3.0` snapshot at
`39a058fa0a71ab0ae60dbdc14a83bab9e4964551` actually contains **90 episodes,
22,410 frames at 20 Hz**. The arm action equals the next same-episode
observation exactly for every nonterminal transition checked.

**Not an exact-command export:** do not feed the historical LeRobot
`action` directly to the robot API or advertise it to SmolVLA as exact
joint-delta actions. For new exact-command data, the shared recorder-v2
contract at `origin/devin/1795882602-recorder-v2@3708e07` uses compressed
per-episode NPZ at ≥256×144 with guarded clean `acts[:6]` in joint deltas,
absolute grip, the originating step, phase and contiguous-chunk markers,
privileged world XYZ + MuJoCo wxyz part poses, and per-family quotas. It keeps
at most five idle rows per run at the 0.001 rad unchanged-grip threshold.
The step gaps must not be treated as new continuous 20 Hz steps. The
generator writes this contract as a parallel archive with task receipts and
a family-quota collection card. All historical LeRobot features and the
legacy `action` label remain available in the production export.

The exact-replay generator adds `action.submitted_delta`,
`action.commanded_target`, and `action.clean_delta` to both exports. Each
is a 7-vector paired with the pre-step observation, ending with absolute
gripper opening (0 closed, 1 open). `action.submitted_delta` is the exact
executed (DART-perturbed and safety-clamped) arm delta;
`action.clean_delta` is the guarded nominal arm delta before DART.
`action.commanded_target` is HOME plus cumulative submitted arm deltas, which
may differ from the engine's target if the engine applies additional limits.
Recorder-v2 also adds the existing measured label as `action.measured_next`
and writes `replay.submitted_delta` for dense replay across pruned idle frames.
`acts` remains the clean corrective delta, and LeRobot's legacy `action` is
unchanged. The trainer defaults to clean simulation commands when available and
converts the real measured targets to deltas.
