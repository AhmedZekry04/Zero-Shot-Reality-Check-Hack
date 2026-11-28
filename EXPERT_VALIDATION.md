# Simulator expert validation

## Follow-up — pose handling and trainer fix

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

Run from the audit directory `/home/ubuntu/repos/rc-dataset-audit/expert_validation` with expert commit `5de4fc7`; CSV links and output paths refer to the audit directory even in the repository copy of this report. The simulator revision and environment are the same as in the initial validation below. Each seed range starts its noise RNG independently at 0. Success and partial/failure definitions are also unchanged.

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
