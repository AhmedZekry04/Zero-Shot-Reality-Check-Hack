# Simulator expert validation

**Historical results only.** The simulator results below used contestant bundle `8eda78f`, not the required updated engine `a4979fc`. Do not reuse these demos or assume the old 1,035-demo collection is compatible without verifying its engine receipts. Commands below describe the historical implementation; the integrated branch uses the shared `infra/eval.py` and `tools/train_bc.py`. See the [audit index](../README.md) for current tools.

## Supported-pose BC pilots

Organiser guidance supplied by the user excludes leaning bolts and edge-standing nuts from evaluation. This supersedes the earlier pose priorities below. Seed selection filters the public spawn layout only; it does not change positions, yaw, fixture placement, clutter, camera jitter or instructions. The fixture's supported public starts in the sampled ranges were a lying small bolt and a flat nut. Tray retained flat washers, lying bolts and standing bolts.

### Expert baselines

| Task and supported seed set | Previous expert | Current expert | Current partial | Fail | Explicit skips |
|---|---:|---:|---:|---:|---:|
| Tray, 20 held-out seeds from 800–824 | 20/20 | 20/20 | 0 | 0 | 0 |
| Fixture, 100–109, both noise settings | 8/8 | 8/8 | 0 | 0 | 0 |
| Fixture, 500–539, clean | 9/20 | 12/20 | 8 | 0 | 7 |
| Fixture, 500–539, noisy | 10/20 | 16/20 | 4 | 0 | 3 |
| Fixture, fresh 900–939, clean | 16/20 | 17/20 | 3 | 0 | 3 |

No previously successful trial regressed in the 48 supported 100–109/500–539 regression trials (27/27 retained); the fresh fixture set was also clean of execution or validation errors. The fixture still has insertion failures under noise and on some displacement/yaw combinations. The two bounded rounds (1) verified lift and palm-relative retention, stopped futile insertion after loss, and tried one alternate shank grasp; (2) allowed the regrasp to close longer, checked the settled drop pose after clearance, corrected clearly off-centre retained tips, and ended known misses without the full idle hold. Round 1 reached 11/20 clean and 14/20 noisy on supported 500–539. Round 2 had one 900-step cutoff versus nine for the old expert on those 40 trials. All 12 round-2 partials in that set missed the bolt; the nut was seated. Some dropped bolts cannot be recovered safely or reachably with one attempt. No new leaning or edge-pose support was added.

Expert artifacts: [tray held-out rerun](tray_pilot/current_expert_eval/bolt_to_tray_0.00_800.csv), [fixture fresh supported seeds](fixture_pilot/supported/bolt_and_nut_to_fixture_0.00_900.csv), [fixture clean supported regression](fixture_pilot/round2/bolt_and_nut_to_fixture_0.00_500.csv), [fixture noisy supported regression](fixture_pilot/round2/bolt_and_nut_to_fixture_0.05_500.csv). The fixture expert cleared the approximate 80% clean gate on the fresh set, but not on supported 500–539; the fixture model is exploratory, not evidence that the expert is broadly reliable.

### Data and contract path

- Tray demo candidates were 700–763, with unsupported seeds screened out; the 56 successes (13,172 action rows, 3,319 image starts) contain 32 flat washers, 17 lying bolts and 7 standing bolts. Fixture candidates were 1100–1159; 31 had supported poses and 23 succeeded (9,633 action rows, 1,213 image starts). The 79 selected episodes are disjoint from both the old sweep and the closed-loop evaluation. Tray lying bolts span −141° to +154° yaw; fixture small bolts span 24 cm in start y and −29° to +25° yaw.
- `tools/render_demos.py` replays the exact submitted actions against the original numeric traces, requiring exact pre/post-state and target parity. Images are taken on pre-action steps 0, 4, 8, … (tray) and 0, 8, 16, … (fixture) for CPU rendering cost. The episode files retain **all** action and proprioception rows. `image_indices` identifies the image-bearing rows; `train_bc.py` builds contiguous 16-step action targets over **all** rows, then trains only on image-bearing starts. It also accepts full-frame legacy files. Goals are rendered once per episode, but not used by the present network.
- Sampled views use the engine's quality-90, 4:4:4 JPEG encoding and the same RGB/BILINEAR resizing as `BCPolicy`. The older recorder's default PIL chroma subsampling was not used for these pilots. Proprioception and action scaling use the same home vector and 0.05-rad increment in training and policy.
- `tools/eval_bc.py` runs the actual `BCPolicy` behind the loopback SDK HTTP v3 `/act` endpoint. It uses the public engine episode manager, checks both echo forms, applies the runner clamp, and counts only applied elements. It renders the same engine observation once per action chunk rather than rendering unused interior steps; ordinary and early-terminal chunk parity were checked for exact observation and state-hash equality. This is a local contract run, not the official Docker practice or judged runner. Privileged state is used only for expert data and offline diagnostics, never sent in the policy envelope.
- All 22,805 clean intended and 22,805 exact submitted actions in the successful demonstrations passed the official runner clamp unchanged, with binary absolute gripper commands. The numeric replay and image checks passed for all 79 episodes. No images were visually inspected.

### Training

Both initial CPU training runs had finished before the request to move training to Modal. The same data, seed (0), 900 steps, batch size 12 and four-action execution horizon were used for the Modal reruns. Only the downloaded Modal checkpoints are used for the reported closed-loop evaluation. From the policy repo, using an authenticated Modal workspace:

```bash
modal run infra/modal_train_bc.py --tray-data "$AUDIT/tray_pilot/sampled" \
  --fixture-data "$AUDIT/fixture_pilot/sampled" --out "$AUDIT/modal_pilot"
```

| Task | L4 sampled batch loss at steps 225 / 450 / 675 / 900 | L4 validation joint MAE / gripper accuracy at step 900 | Initial CPU loss / validation MAE / gripper accuracy at step 900 |
|---|---|---|---|
| Tray | 0.2024 / 0.1214 / 0.1576 / 0.1004 | 4.46 mrad/step / 94.5% | 0.1072 / 4.42 mrad/step / 94.8% |
| Fixture | 0.2109 / 0.2230 / 0.1441 / 0.2125 | 6.36 mrad/step / 95.9% | 0.1736 / 6.37 mrad/step / 95.8% |

Each L4 training loop took 7 s, excluding upload, startup, and download. Validation uses only two held-out demonstration episodes for tray and one for fixture, and evaluates expert observations rather than recovery after BC errors. Gripper accuracy alone can overstate control quality because expert gripper labels stay constant for long intervals.

At steps 0 and 4 of tray seed 700 and steps 0 and 8 of fixture seed 1101, the stored frames exactly match the downsampled engine contract JPEGs and the stored proprioception is within 1e-6. An offline probe of the L4 checkpoints found first-action joint MAE of 4.49/4.86 mrad (train/validation) for tray and 7.17/9.39 mrad for fixture. Replacing validation images with random training images, while keeping proprioception fixed, raised those validation errors to 5.84 and 10.27 mrad. This suggests the model uses visual information, but does not establish robust object localization. There was no observed pixel preprocessing mismatch in the parity sample, and training and inference use consistent arm scaling.

The training logs and policy self-tests are in [tray Modal logs](modal_pilot/tray/) and [fixture Modal logs](modal_pilot/fixture/). Both downloaded checkpoints passed the SDK self-test (`13 passed · 1 skipped · 0 notes`, `ALL PASS`). The legacy dense-image format separately completed a two-step CPU smoke test and saved both checkpoint files after the sparse loader change.

### Closed-loop evaluation

The primary evaluation uses one independent policy per task, a 1,200-step budget, and four executed actions per SDK call. The held-out seed lists are in the expert CSVs linked above; the corresponding BC JSONL results are in [tray eval](tray_pilot/eval-modal/) and [fixture eval](fixture_pilot/eval-modal/).

| Task | Expert success / partial / fail | BC success / partial / fail | Mean expert score | Mean BC score (best) |
|---|---|---|---:|---:|
| Tray | 20 / 0 / 0 | 0 / 0 / 20 | 104.277 | 0.471 (3.930) |
| Fixture | 17 / 3 / 0 | 0 / 0 / 20 | 70.436 | 0.051 (0.537) |

All 40 BC trials reached the step limit without contract or engine errors. Mean cumulative SDK request time on CPU was 6.78 s (tray) and 6.67 s (fixture), below the 90 s budget; this excludes simulator rendering time. The runner clamp recorded 12,502 elbow-range and 1,800 other joint-limit hits on tray (19/20 episodes), and 3,504 elbow-range and 20,800 other joint-limit hits on fixture (20/20). These are per-joint hits, not distinct steps. Neither model had per-step increment or gripper range hits. The engine scaled 29 TCP-speed substeps on tray, with no elbow-speed or step-clamp events; fixture had no engine scaling. Reapplying the runner clamp offline to the expert's matched held-out actions found no hits; expert engine-scaling counters were not recorded in that sweep.

- **Tray:** No goal counted among 10 washer, 6 lying-bolt and 4 standing-bolt starts. In 14/20 trials, the part never rose by even 3 cm at the sampled chunk boundaries. Most lying-bolt trials saw some upward displacement, but none achieved stable placement; some had a large displacement away from the tray, and one still held the bolt at timeout. No standing bolt rose by 3 cm.
- **Fixture:** Neither part rose by 3 cm in any of the 20 trials at the sampled boundaries, and no placement counted. Grasp acquisition failed before precise two-part placement could be meaningfully assessed.

One bounded tray follow-up changed only execution length, from four actions to two, on seed 800 (standing bolt) and seed 801 (washer), for 450 steps—well beyond the time the expert needed. Both attempts still scored zero with no lift over 2 mm. Seed 801 had no runner clamp hits at two actions yet still failed to lift; seed 800 still hit the elbow range. Shorter execution did not restore pickup on this pair. This was a diagnostic, not a new 20-seed result.

**Recommendation:** Do not scale the same successful-only collection yet. The primary failure is acquiring the object reliably in closed loop, not a protocol or timing error. Persistent-target integration can magnify biased delta predictions after drift, but the range hits alone do not explain the failures. Validate a tray pickup milestone first, with an episode-level validation split and a small collection of expert corrections from states the BC policy actually reaches. Keep fixture exploratory until tray acquires objects reliably and the fixture expert clears its held-out reliability gate more consistently.

## Historical follow-up — pose handling and trainer fix

**Keep the joint-task collection gate closed.** The leaning-bolt tray repair passed the original regressions, but the fixture expert is still unreliable across start poses. Do not generate a new BC corpus or run a learned-policy comparison on it until the recovery paths pass another pose-stratified evaluation.

### What changed

- The offline expert reads the live part orientation, not a seed or episode label. A leaning tray bolt is lifted, laid on its side, and regrasped before using the original tray placement. Short leaning fixture bolts use an angled approach that keeps the gripper body back from the fixture, then laydown and a checked shank regrasp. An edge-standing nut is grasped across its side, turned face-flat, set down and regrasped with the existing flat-nut skill. Ordinary standing/lying tray bolt, washer, flat nut and lying small-bolt paths were retained. All original action and observation logging fields are unchanged.
- `BCNet.forward` now uses `.reshape` to split camera channels from the trainer’s non-contiguous NCHW input. Normal `tools/train_bc.py --steps 12 --batch 4` ran on the prior 4 episodes / 1,549 rows and produced a checkpoint. The SDK self-test on the diagnostic weights reported `13 passed · 1 skipped · 0 notes` and `ALL PASS`. In a fixed-seed 120-step run, the mean training loss dropped from **0.3650** (first 20 steps) to **0.2980** (last 20); final held-out-episode action MAE was **4.51 mrad/step**. This verifies the trainer fix, not closed-loop performance.

### Follow-up results

Seeds **100–109** (original) and **500–539** (unseen), each at noise fraction 0 and 0.05 (σ = 0.0025 rad before clipping). All **24/24** successful baseline trials remained successful. No execution or trace-validation errors occurred in 200 trials.

| Task | Seeds | Noise fraction | Success | Partial | Failure | Goal skips | Step limits |
|---|---|---:|---:|---:|---:|---:|---:|
| Tray | Original | 0 | 10/10 | 0 | 0 | 0 | 0 |
| Tray | Original | 0.05 | 10/10 | 0 | 0 | 0 | 0 |
| Tray | Unseen | 0 | 40/40 | 0 | 0 | 0 | 0 |
| Tray | Unseen | 0.05 | 40/40 | 0 | 0 | 0 | 0 |
| Fixture | Original | 0 | 6/10 | 4 | 0 | 2 | 1 |
| Fixture | Original | 0.05 | 4/10 | 5 | 1 | 2 | 4 |
| Fixture | Unseen | 0 | 16/40 | 24 | 0 | 10 | 1 |
| Fixture | Unseen | 0.05 | 10/40 | 29 | 1 | 10 | 19 |

Tray success by start pose (original / unseen, both noise settings): **leaning bolt 4/4 / 14/14**, lying bolt 4/4 / 20/20, standing bolt 2/2 / 6/6, flat washer 10/10 / 40/40. No tray goals were skipped.

| Fixture start pose | Original success | Unseen success | Original explicit skips | Unseen explicit skips |
|---|---:|---:|---:|---:|
| Leaning bolt, flat nut | 1/6 | 0/16 | 4 | 16 |
| Leaning bolt, edge nut | 0/2 | 2/8 | 0 | 4 |
| Lying bolt, flat nut | 8/8 | 19/40 | 0 | 0 |
| Lying bolt, edge nut | 1/4 | 5/16 | 0 | 0 |

All **24 explicit skips** were small-bolt goals. They are not the same as the **63 unmet bolt goals** and **3 unmet nut goals** at termination; a placement can be attempted and miss, or the step budget can expire. The pose buckets use the simulator's public spawn-layout labels, with the engine's lying check also recorded at reset. See [by_pose.csv](followup/by_pose.csv) for per-pose outcome, skip, and unmet-goal counts split by noise, and [per_seed_results.csv](followup/per_seed_results.csv) for stop reasons, lift diagnostics, and terminal placement flags.

All **93,572** clean labels and **93,572** exact submitted actions passed the engine parser unchanged at the per-step bounds; every gripper target was binary. Separately, against the recorded pre-action target, the runner's absolute-limit check clipped **2,061** clean labels and **1,966** submitted actions, all at the elbow and three also at wrist 1 in each stream. The simulator applied a different target increment than submitted on **1,966** steps (tolerance 1e−12 rad). These are legal per-step requests at an absolute joint limit, not invalid action rows or evidence of measured motion. This is why the submitted, applied, and measured signals must stay separate.

### Verified failure modes

Three bounded iterations were tested: initial laydown and nut push; an angled small-bolt grasp and active nut reorientation instead of push; then faster staging, horizontal alignment and checked small-bolt regrasp. The nut push could slide the part without tipping it. The final version has no seed-specific branches.

- Fixture seed **100**, clean: the angled grasp lifted the leaning bolt, and the bolt lay flat after release, but the second grasp did not lift it; the expert skipped insertion. Seed **102** also failed the checked shank lift. This does not mean the initial leaning grasp failed.
- Seed **107**, clean: the nut seated and the flattened bolt was successfully regrasped, but it had dropped back to the table before the over-hole waypoint. Seed **108**, clean: the nut was lifted and flattened but not lifted on the second grasp; the bolt subsequently seated. The current legacy flat-nut pick can miss without adding a skipped-goal flag.
- Unseen seed **501**, noisy: the nut was reoriented but missed on the second grasp, and the bolt was still held at the expert's 900-step cutoff. Timeouts, terminal pose failures and explicit skips are kept separate in the CSVs. This is the expert's original offline horizon, not the competition's 1,200-step cap.

### Reproduce the follow-up sweep

Run from the original audit workspace with expert commit `5de4fc7`. The linked CSVs are bundled here. The simulator revision and environment are the same as in the initial validation below. Each seed range starts its noise RNG independently at 0. Success and partial/failure definitions are also unchanged.

```bash
export PYTHONPATH=/home/ubuntu/repos/reality-check-contestants/engine:/home/ubuntu/repos/Zero-Shot-Reality-Check-Hack/tools
export OPENBLAS_NUM_THREADS=1
for task in bolt_to_tray bolt_and_nut_to_fixture; do
  for noise in 0 0.05; do
    .venv/bin/python validate_expert.py --task "$task" --noise "$noise" --seeds {100..109} --out followup/final
    .venv/bin/python validate_expert.py --task "$task" --noise "$noise" --seeds {500..539} --out followup/final
  done
done
.venv/bin/python followup/summarize.py
```

For the trainer smoke test, run from the policy repository with the same virtual environment:

```bash
AUDIT=/home/ubuntu/repos/rc-dataset-audit/expert_validation
"$AUDIT/.venv/bin/python" tools/train_bc.py --data "$AUDIT/dataset" --out "$AUDIT/followup/layout-smoke" --steps 12 --batch 4
"$AUDIT/.venv/bin/python" scripts/selftest.py --weights "$AUDIT/followup/layout-smoke"
```

The sweep uses headless physics; no new observations with camera frames, BC performance experiment, closed-loop policy score, or 1,000-episode collection were attempted. Recommended next step: instrument and verify second grasps for both fixture parts, shorten staged moves and add bounded recovery before repeating the fixture sweep.

## Initial Phase 4 baseline — Simulator expert validation

**Recommendation: fix the expert before scaling.** It completed both public tasks, but the fixture task succeeded in only **8/20** runs and the tray expert failed on every leaning-bolt start tested. Keep the verified successes as a debugging/training smoke set, not as representative task coverage.

## Scope and rules

- Contestant engine `8eda78fe605407ff01de3f8d2ab461b2601a3c72`; team baseline `6ff08bd45d18c0494c948d5803ed4b5b455feec6`. Local public profile, 20 Hz, Python 3.11.18, MuJoCo 4.0.1, NumPy 2.4.6 and Pillow 13.0.0. Headless physics for the sweep; CPU Mesa/EGL replay for images. The original expert cap was 900 steps, not the contest's 1,200. No hidden tasks, judged seeds, HTTP/delayed policy loop, or safety-enforced runs.
- [RULES.md, “Data, parts and models”](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/reference/contestants/RULES.md#data-parts-and-models) allows team-collected simulation data. `KNOWN-ISSUES.md` KSI-023 specifically recommends re-recording simulator training data for the current cell. This permits offline demonstrations based on the public simulator; the rules do not separately name privileged IK. `SUBMIT.md` and the API put the judged policy behind the observation-only contract, and `RULES.md` forbids trying to learn hidden task contents. No privileged state was added to the judged policy or to BC model inputs.
- In `tools/expert.py`, `Expert.ik` uses MuJoCo site FK/Jacobians and damped least squares, `go` tracks waypoints relative to the simulator target, and `pick/place_tray/place_hex/insert_hole` use privileged public-scene part/seat geometry. The recorder now binds IK to the active model after reset (the tray variants swap scenes). No grasp, IK gains, waypoint, or insertion strategies were changed. The original controller and instrumented one had identical success flags, counted placements, scores and step counts across all 40 trials.

## Results

Same ten seeds (**100–109**) for each task/noise condition. At `--noise 0.05`, the injected Gaussian has σ = **0.0025 rad per joint** before clipping, on noisy moves only; the scaling parameter is a fraction of 0.05 rad, not 0.05 rad noise. Each condition starts the noise RNG at 0 and processes ascending seeds.

| Task | Noise fraction | Success | Partial | Failure | Execution error |
|---|---:|---:|---:|---:|---:|
| `bolt_to_tray` | 0 | 8/10 | 0 | 2 | 0 |
| `bolt_to_tray` | 0.05 | 8/10 | 0 | 2 | 0 |
| `bolt_and_nut_to_fixture` | 0 | 4/10 | 5 | 1 | 0 |
| `bolt_and_nut_to_fixture` | 0.05 | 4/10 | 5 | 1 | 0 |

Success = engine success hold; partial = no success hold but at least one terminal placement counted; failure = zero placements, even if the scorer gives approach-distance points. Results by seed **did not change** with noise, but duration and score did. [per_seed_results.csv](per_seed_results.csv) has both runs per seed, scores, step counts, stop reasons, start poses, skipped goals, pick-lift diagnostics, final placement flags and separate execution/validation error columns.

| Task / start | Seeds | Result at both noise settings |
|---|---|---|
| Tray, flat washer | 101, 103, 105, 107, 109 | All success |
| Tray, lying bolt | 106, 108 | Both success |
| Tray, standing bolt | 100 | Success |
| Tray, leaning bolt | 102, 104 | Both failed: grasp lifted the bolt ~17.5 cm; terminal bolt was released and at rest but its tip was outside the tray. This is a placement failure, not failure to lift. Scores ~4.13 are approach points, not placement credit. |
| Fixture, lying bolt + flat nut | 101, 104, 106, 109 | Both goals placed on every run |
| Fixture, leaning bolt + flat nut | 100, 102, 105 | Nut only; insertion path was skipped because the bolt was not lying |
| Fixture, lying bolt + edge nut | 103, 108 | Bolt only; `pick` rejected the non-flat nut |
| Fixture, leaning bolt + edge nut | 107 | Both goals skipped; neither placed |

No terminal decoy violation. These seeds cover both tray object types, all three tray bolt poses, both small-bolt fixture poses, both nut poses, and both fixture spawn orders. They do not estimate judged/generalization performance.

## Recorder and action checks

The `tools/expert.py` export keeps BC's existing keys. All views are 96×54 RGB per camera, channel-stacked wrist/left/right, using the existing JPEG round-trip and resize (not raw wire JPEGs). The goal triplet is saved once per episode, keyed by `goal_eps`; `imgs` is the pre-action triplet per step. The action and terminal metadata are:

| NPZ field | Meaning |
|---|---|
| `props`, `instr`, `pre_state`, `post_state` | Legacy measured joint position + measured gripper, actual seed-specific instruction, and full measured state before/after each step (6 joint positions, gripper opening, 6 velocities, 3 TCP positions, 4 TCP quaternion values in wxyz order). |
| `acts` | Clean intended joint increments and absolute gripper target, float32 for BC. |
| `submitted_actions` | Exact six float64 increments sent to `env.step` after noise/clipping and the unchanged absolute gripper target. Not the applied increment. |
| `target_before`, `applied_target_delta` | Simulator target before step and actual target change after its limits; diagnostic only, not an observation or learned target. |
| `measured_joint_delta` | Post-minus-pre measured joint position; diagnostic only. |
| `eps`, `step`, `task`, `seed`, `noise`, `terminal`, `outcome`, `end_reason` | Seed-valued episode ID (within a task/noise stream), zero-based pre-action step, per-row provenance, one final-row terminal flag, labeled episode outcome and stop reason. Use the task/noise/seed tuple across streams; BC remaps episode IDs per file. |

All **12,265** clean labels and **12,265** exact submitted actions in the headless traces passed the official engine action parser and runner boundary **without** clamping. The maximum submitted arm magnitude was exactly 0.05 rad; gripper targets were binary **0 closed / 1 open**. Checked continuous states and targets within each episode, strict terminal flags, and exact post-minus-pre measured differences. Noise changed **6,439** submitted rows; no-noise clean labels equal submitted actions after float32 serialization. Actual target increments matched submitted increments within 1e−12 in this sweep (the fields are separate even when limits do not change the command). **117** rows nevertheless exceeded ±0.05 rad in measured displacement; the largest measured magnitude was **0.06881 rad**. Those are not invalid command labels.

## BC compatibility

The verified `dataset/` contains **4 successful rendered episodes / 1,549 steps**: tray seeds 100 (clean standing bolt) and 101 (noisy washer), fixture seeds 101 (clean) and 104 (noisy). All four replays matched their headless numeric traces exactly and passed the image checks (three nonconstant, changing views per episode; correct shapes and ordering from the recorder). Images were verified programmatically, not visually.

The **file schema is compatible**, but the **unmodified trainer is blocked**. `tools/train_bc.py --steps 2 --batch 4` loaded the first three rendered files (868 samples, 555 train / 313 validation) and then failed on its first network forward pass at `policy/net.py:71`: `RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.` The batch is NHWC in the file, as expected; the trainer permutes it to non-contiguous NCHW and `BCNet.forward` tries to merge batch and camera dimensions with `.view()`.

A diagnostic-only process called the same trainer with its network input made contiguous just before `BCNet.forward`. The same three files then completed two CPU iterations and saved weights. The local SDK self-test with those weights reported `13 passed · 1 skipped · 0 notes` and `ALL PASS`, including a valid four-action chunk on the sample observation. No trainer or policy source was changed. This confirms numerical/loader compatibility, not a useful learned policy or closed-loop success. BC reads only `imgs, props, acts, eps, instr`; it trains on **clean intended** commands even on noisy rollouts, and ignores target, post-step, goal images and other diagnostic fields.

Before collecting at scale, add a supported path for a leaning small bolt and an edge-standing nut, fix the leaning-bolt tray release, and fix the trainer's tensor layout. Rerun a pose-stratified sweep on new seeds (including the currently unsupported poses) before expanding collection; keep clean success trajectories separate from partial and failed episodes.

## Reproduce

For the initial baseline only, use the recorder-only policy revision `741bae3` with the baseline audit harness and the pinned engine above. Run from the audit directory in a Python environment containing the engine dependencies:

```bash
export PYTHONPATH=/home/ubuntu/repos/reality-check-contestants/engine:/home/ubuntu/repos/Zero-Shot-Reality-Check-Hack/tools
export MUJOCO_GL=egl LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for task in bolt_to_tray bolt_and_nut_to_fixture; do
  for noise in 0 0.05; do
    .venv/bin/python validate_expert.py --task "$task" --noise "$noise" --seeds {100..109} --out sweep
  done
done
.venv/bin/python validate_expert.py --task bolt_to_tray --noise 0 --seeds 100 --out dataset --replay sweep
.venv/bin/python validate_expert.py --task bolt_to_tray --noise 0.05 --seeds 101 --out dataset --replay sweep
.venv/bin/python validate_expert.py --task bolt_and_nut_to_fixture --noise 0 --seeds 101 --out dataset --replay sweep
.venv/bin/python validate_expert.py --task bolt_and_nut_to_fixture --noise 0.05 --seeds 104 --out dataset --replay sweep
```

`sweep/` contains numerical diagnostics for all outcomes, not BC-ready camera trajectories. Do not train on that directory or treat partial/failures as successful demonstrations. The CLI's existing retention convention is unchanged: `--keep success` keeps successes; `--keep all` also keeps partials. The audit harness independently records and classifies all trials.
