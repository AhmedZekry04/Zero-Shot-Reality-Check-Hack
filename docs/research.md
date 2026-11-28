# Reality Check: generalizing beyond the two public tasks

**Decision criterion:** rank by finished mock repetitions first, then engine points at the same
seeds and caps. A public score is a regression check, not a proxy for hidden composition. The
engine's scoring cliff (finished starts at 75 for a perfect max-length finish vs. less than 15
unfinished) makes recovery more valuable than faster open-loop motion. Four unpublished tasks
carry 75% of the actual judge score. Treat the six mock tasks as a diagnostic, not evidence of
the contents of hidden evaluation.

## What applies here

- **Fresh demonstrations matter.** [MimicGen](https://arxiv.org/abs/2310.17596) decomposes seed
  demonstrations into object-centric segments, transforms them to new object poses and only
  retains physically successful rollouts. [RoboCasa](https://robocasa.ai/) broadens scenes and
  task combinations. Here the useful analogue is reusable grasp, place, insert and recover
  phases across the *published kit*, logged under v13 with synchronized current and goal views.
  Pre-v13 trajectories are not interchangeable with this cell (KSI-023). The [90 real LeRobot
  episodes](https://huggingface.co/datasets/w3joe/reality-check-dataset) can inform appearance and
  grasp geometry. The dataset card confirms 20 Hz and the same gripper polarity, but the six
  arm action columns are **next measured absolute positions**, not commanded deltas. Subtract
  the current measured joints after checking wraparound (20 recordings preserve a J6 +2π
  source correction) to obtain an achieved-motion proxy. Check timestamps, joint limits and
  per-joint clipping rates; don't silently mix these proxies with commanded sim deltas.
- **Goal images are spatial evidence, not a complete program.** [VIMA](https://arxiv.org/abs/2210.03094)
  demonstrates compositional multimodal prompts in tabletop simulation; [Transporter Networks](https://arxiv.org/abs/2010.14406)
  use spatial correspondence for data-efficient rearrangement, including image-goal tasks.
  Ground kind and size jointly with goal pixels, use the instruction to resolve order and decoys,
  and avoid literal wrist-view subtraction: the goal wrist image is captured from a different
  pose. Start with shared camera encoders or side-view feature matches rather than scalar
  language or image embeddings alone.
- **Insertion needs a different control regime.** [IndustReal](https://arxiv.org/abs/2305.17110)
  shows the relevance of contact-aware simulation and local correction to tight assembly.
  [RVT-2](https://github.com/NVlabs/RVT) illustrates how multi-view spatial features can predict precise
  robot actions; its RGB-D/3D recipe isn't a drop-in for RGB JPEGs. An M30 through an M33 washer
  has only millimetres of radial clearance. Fit object and seat geometry from both side views,
  check wrist alignment near contact, use small constrained increments, and retreat and
  reobserve on stall instead of retrying the same trajectory. No force or simulator part state
  enters the submission policy.
- **Chunking helps the timing budget; it doesn't fix distribution shift.**
  [ACT](https://arxiv.org/abs/2304.13705) learns action sequences with a transformer and latent
  actions; [Diffusion Policy](https://arxiv.org/abs/2303.04137) uses a receding action horizon for
  multimodal control. A deterministic decoder is the cheapest ablation; shorten the executed
  prefix before contact. [DAgger](https://proceedings.mlr.press/v15/ross11a.html) labels states
  encountered by the learner; [DART](https://arxiv.org/abs/1703.09327) perturbs the expert to collect
  recovery states without initial learner rollouts. DART does not add a missing skill. A BC
  validation loss can improve while closed-loop completion remains zero.
- **Pretrained VLAs help semantics, not this action space by default.**
  [SmolVLA](https://arxiv.org/abs/2506.01844) is the lowest-cost named LeRobot VLA to adapt;
  [π0](https://arxiv.org/abs/2410.24164) and [π0.5](https://arxiv.org/abs/2504.16054)
  bring more cross-embodiment data and flow decoding, but still need an action head and reliable
  UR12e examples. [FLUX 3 Action](https://github.com/black-forest-labs/flux-action) is a 7B
  video-conditioned world-action model; v13 KSI-030 reports a finite synthetic action from an
  SO-101 checkpoint on the judged RTX PRO 6000 using NATTEN `flex-fna`, **not** evidence of fit
  on L4 or UR12e on this task. [Visual Foresight](https://arxiv.org/abs/1812.00568) provides a
  goal-image planning precedent, but video rollout or diffusion search multiplies inference
  cost at the very steps where visual feedback matters. [Code as Policies](https://arxiv.org/abs/2209.07753)
  is good evidence for composing primitives from language when grounding is reliable; run
  an offline planner at most once per episode and keep geometry/control in the fast loop.

## Ranked candidates for this deadline

The order is a pre-run engineering estimate, not measured ranking. Candidate 1 and 2 are a
controlled data-matched comparison: both use all six images, proprioception and the same
instruction features; the current prototype features are just the task nouns, so neither
prototype should be expected to solve language order without richer labels and demos.

| Rank | Architecture and I/O | Data and build | Compute and primary risk |
|---|---|---|---|
| 1 | **Goal-attention ACT-lite**: shared spatial CNN grid tokens from current and goal triplets, source/camera and pixel embeddings, proprio + instruction features in action queries. Predict 16 joint-delta/gripper actions, execute 4. | Prototype `goal-attention`; deterministic 2-layer query decoder, not full ACT/VAE. Train from v13 noisy expert, then add segmented synthetic demos for each goal primitive. ~3–6 h with shared pipeline. | Single L4, tiny weights, one forward per chunk, offline startup. Must measure p95; 300 calls at 4 actions/call allow 300 ms/call average including HTTP. 96×54 inputs and only public demos can miss pose/contact or ignore goals. |
| 2 | **Goal-pair BC**: shared spatial-softmax camera embeddings of both triplets, concatenate current/target and their residual with language and proprio, MLP chunk head. | Prototype `goal-cnn`; same demos, steps, and execution prefix as rank 1 and non-goal BC. ~1–3 h. Strong rapid ablation of whether goal pixels carry signal. | Single L4 or CPU for inference, small snapshot. Global feature compression and 2D residuals can fail across viewpoint shifts or similar-looking kit parts. |
| 3 | **Modular multi-view pose + skill planner**: high-res RGB keypoints/correspondences → fixture/part 6D pose, part-to-seat graph from language plus goal image, bounded IK and phase verification → short action chunks. | Synthetic v13 pose labels, known public CAD geometry, expert phases, optionally real frames for appearance adaptation. Use multi-view PnP/triangulation and symmetric pose targets, then a wrist visual servo. ~8–14 h if bolt regrasp and insertion primitives need revision. | Detector on L4, local IK on CPU, no per-step VLM or engine-state access. Best structural composition path; pose bias, occlusion and grasp slip can make millimetre insertion fail. |
| 4 | **π0.5 adaptation**: language, discretized proprioception and three camera views into a PaliGemma backbone plus flow-matching action expert; stock checkpoint has no separate goal-image input. Feed grounded goal/order text first; adding goal views changes training and the latency test. | [LeRobot pi05 base](https://huggingface.co/lerobot/pi05_base) and [OpenPI](https://github.com/Physical-Intelligence/openpi). Fit UR12e state/action stats and camera mapping, then try an expert-only or LoRA run on fresh sim trajectories. Use vetted real trajectories as a separate adaptation stage, not an unfiltered label mix. SmolVLA is a cheaper fallback. | Published OpenPI planning figures are >22.5 GB for LoRA, >70 GB for full tuning, not measured on this LeRobot port. The 14.47 GB checkpoint and tokenizer must ship offline. Full adaptation and held-out validation in one overnight run are unverified. |
| 5 | **FLUX 3 Action / goal-image world-action**: condition on short current video, text and goal, predict actions; no online video sampling in the initial eval. | Requires new episode/history adapter, UR12e action fine-tune and matched train/serve preprocessing. Assess only after the lightweight policies. | Highest download/load and GPU-memory risk. v13 import success isn't a latency or score result. Defer until L4/A10G and 90 s budget measurements justify training spend. |

## Evaluation and decision gates

- Compare 4 fresh seeds × 8 tasks on the pinned image. The mock intentionally exercises alternate
  sizes/seats, swapped decoy locations, an enforced nut order, washer over a hole, washer on a
  standing bolt, bolt through a washer and a bolt standing in the tray. The official runner scores
  completions including hold, precision, and speed; do not compute a replacement partial score.
- At 4 executed actions per call, target well below 300 ms average; inspect p95, per-episode
  cumulative time and abnormal endings. CPU RSS is not the contest's combined memory. The
  published draft says 8 CPU, Python only, 30 min startup, 90 min whole run, writable `/scratch`
  only, and RTX PRO 6000 Blackwell (96 GB); check the dashboard for the final combined limit.
- Do not use mock seeds or task definitions for training; if tuning repeatedly on this suite,
  add another mock verification suite. Use a disjoint training-only synthetic pack with
  rephrased instructions, different compositions and a randomized mix of clutter/poses/fixtures.

### Privileged CPU reference (not an eligible policy)

Public profile on 9000–9003, 1,200 steps, headless, ground-truth part, fixture and contact state.
There is no policy wall time or latency measurement for this row.

| Task | Pilot completed / mean points | Round 2 completed / mean points |
|---|---:|---:|
| `bolt_to_tray` | 4/4 · 104.13 | 4/4 · 104.19 |
| `bolt_and_nut_to_fixture` | 1/4 · 26.58 | 2/4 · 43.24 |
| `mock_m24_hole_decoy` | 0/4 · 3.63 | 3/4 · 65.36 |
| `mock_m36_then_m24` | 3/4 · 66.26 | 4/4 · 82.25 |
| `mock_washer_over_hole` | 0/4 · 0.00 | 4/4 · 100.28 |
| `mock_washer_on_standing_bolt` | 0/4 · 0.00 | 4/4 · 99.69 |
| `mock_bolt_on_washer` | 0/4 · 0.00 | 1/4 · 20.22 |
| `mock_bolt_standing_tray` | 0/4 · 0.00 | 4/4 · 90.43 |

Round 2 public mean **73.72** (6/8 completions), mock mean **76.37** (20/24, versus 3/24).
The washer-bore approach added one completion (seed 9001); edge-nut recovery added another
on `mock_m36_then_m24` (seed 9000). A near-head grasp for short insertion bolts added
one completion on `bolt_and_nut_to_fixture` (seed 9000). A higher pickup for small lying
bolts improved the mixed-spawn synthetic standing task `train_stand_0` from **6/16 to 15/16**
(training seeds 20000–20015, no noise), without changing held-out completion counts.
This improves lying-bolt pickup, not the initial grasp of a leaning bolt. Bolt-through-washer and the public
bolt-and-nut task both remain unreliable. These are privileged physics-only results,
not submission scores.

| Candidate | Data size | Train time / GPU | Public points | Mock points | Completion % | `/act` p95 | Load seconds | Peak memory |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Public leaderboard baseline (team-reported) | — | — | 55 | — | — | — | — | — |
| Local v1 BC (seeds 0–3, team-reported) | 132 demos | — | 12.7 | — | — | — | — | — |
| Interim BC | 311 demos / 71,371 frames | 97.11 s / H100 | 0.16 | 0.19 | 0% (0/32) | 15.0 ms | 2.81 s | 2,702 MiB |
| Interim Goal-CNN | same | 112.65 s / H100 | 13.03 | 0.17 | 3.13% (1/32) | 25.7 ms | 3.75 s | 2,729 MiB |
| Matched BC | 1,035 demos / 290,030 frames | 357.74 s / H100 | 24.32 | 0.42 | 6.25% (2/32) | 14.5 ms | 2.80 s | 2,702 MiB |
| Matched Goal-CNN | same | 521.26 s / H100 | 13.02 | 0.68 | 3.13% (1/32) | 22.3 ms | 2.79 s | 2,701 MiB |
| Matched Goal-attention | same | 527.04 s / H100 | 14.00 | 0.37 | 3.13% (1/32) | 24.5 ms | 2.83 s | 2,702 MiB |
| BC + DAgger iteration 1 (stops measure-only) | 1,035 demos + 96 rollouts / 323,166 frames | 274.61 s / H100 | 24.98 | 0.68 | 6.25% (2/32) | 14.5 ms | 2.82 s | 938 MiB |
| π0.5 LoRA pilot (RTX PRO 6000 eval) | 187 demos / 50,701 frames | 340.35 s / H100 | 0.053 | 0.096 | 0% (0/32) | 168.9 ms | 77.62 s | 12,725 MiB |

The leaderboard baseline is a submission reference only: the participant bundle does not
identify its policy or weights. No learned checkpoint here has demonstrated that it clears 55.
All 96 matched repetitions scored without policy failures in the pinned v13 image on
NVIDIA A10. Load is median time to `/readyz`; peak GPU memory includes the renderer.
All four completions were on `bolt_to_tray`. None of the three policies completed the
second public task or any mock repetition. BC had the highest public score, while
Goal-CNN's lead on mock points came entirely from partial credit. Do not submit these
checkpoints. The evaluation seeds are held out, but this data mixture includes collection
on the public and mock task definitions. The results therefore do not measure
generalization to unseen task compositions. Raw results are under
`v13-transit-dart-r3-full1000/<architecture>/evaluations/run-*/result.json` on the private
Modal volume.

The interim policies used the same frozen receipt-backed manifest and 3,000 optimizer
updates at batch 128. Collection used training-only seeds but reused the selected
public and mock task definitions; this tests held-out seeds, not held-out compositions.
Each policy ran all 32 repetitions in the pinned v13 harness (seeds 9000–9003)
without protocol failures, on A10 for BC and A10G for Goal-CNN. Load seconds are
median process start to /readyz; peak GPU memory includes the renderer. Goal-CNN
completed `bolt_to_tray` at seed 9001; both policies scored near zero on
`bolt_and_nut_to_fixture`.

The matched BC run exceeded simulated real-arm stop thresholds on **27/32**
repetitions. On the eight public repetitions it exceeded **150 N TCP force** on
8/8, **25 kg·m/s momentum** on 1/8, and **300 W power** on 5/8. The simulator
averages each measure over the 50 ms control step; judged runs log but do not
enforce these limits. A public-only A10 trial capped each joint delta at 0.035 rad
and its step-to-step change at 0.015 rad, seeded by measured joint velocity.
It reduced notices from 8/8 to 6/8, but public points fell from 24.32 to 11.97
and peak momentum and power increased. The limiter was not enabled.

DAgger iteration 1 added 33,136 expert labels from mixed rollouts on training
seeds 25000–25011. On the measure-only v13 harness all 32 repetitions scored;
the only completions were `bolt_to_tray` at seeds 9000 and 9003. Compared with
matched BC, public points rose from 24.32 to 24.98 and mock points from 0.42
to 0.68, but the completion rate stayed at 2/32, the second public task
scored zero, and safety notices rose from 27/32 to 28/32. This does not clear
the 55-point reference. The 938 MiB peak is the maximum sampled GPU use in
the one-task workers, rather than a direct memory comparison with the
multi-task matched-policy workers. The result is on the private Modal volume
at `v13-bc-dagger-r3-i1/bc/evaluations/result.json`. Iteration 2 was not
started under the measure-only setup.

### Enforced protective stops

The public engine used here is participant bundle `8eda78f` (upstream
`d2d6c871a906`) with the v13 amd64 policy-image digest
`sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4`.
Compared with the preceding v11 bundle, this revision adds engine-side early
termination and renders the goal triplet from the varied episode scene with
goal parts seated and the arm parked. The published engine still defaults to
measuring only, so these experiments set `RC_SAFETY_STOP=enforce` explicitly.

The 1,035-demo snapshot was recorded with the v13 bundle and per-episode goal
triplets, but without enforced stops. The frozen manifest and shard receipts
do not embed an engine revision; provenance comes from the collector's bundle
checkout and its use of the v13-only `episode_goal.frames()` API.
Replaying the **stored nominal labels** under enforcement stopped **316/1,035**
episodes: 315 at TCP force and one at power. This is not the exact stop count
for the original DART trajectories: the recorder saved the clean targets,
not the perturbed actions actually executed.

The limited expert keeps the negative-elbow IK branch used at home and
limits commanded motion using the flange Jacobian: 0.22 m/s, a 2.0 m/s²
linearized slew limit, and a joint-delta slew cap. These command limits are
not guarantees on measured force, momentum, or power.

| Expert task, seeds 9000–9003 | Original: completed / points / stops | Limited: completed / points / stops |
|---|---:|---:|
| `bolt_to_tray` | 4/4 / 104.19 / 0 | 4/4 / 101.83 / 0 |
| `bolt_and_nut_to_fixture` | 2/4 / 43.24 / 2 | 1/4 / 23.39 / 3 |
| `mock_m24_hole_decoy` | 1/4 / 21.43 / 3 | 1/4 / 23.50 / 3 |
| `mock_m36_then_m24` | 4/4 / 80.99 / 0 | 4/4 / 84.36 / 0 |
| `mock_washer_over_hole` | 4/4 / 100.28 / 0 | 4/4 / 98.54 / 0 |
| `mock_washer_on_standing_bolt` | 4/4 / 99.69 / 0 | 4/4 / 93.23 / 0 |
| `mock_bolt_on_washer` | 1/4 / 23.42 / 3 | 1/4 / 24.59 / 3 |
| `mock_bolt_standing_tray` | 3/4 / 71.36 / 1 | 3/4 / 70.05 / 1 |
| Public mean | 6/8 / 73.72 / 2 | 5/8 / 62.61 / 3 |
| Mock mean | 17/24 / 66.19 / 7 | 17/24 / 65.71 / 7 |

The corrected limited expert did not reduce stops across this pack. Enforced
collection retains only successful episodes, so it drops every protective-stop
rollout. The corrected `v13-enforced-safe-motion-r2` dataset does not reuse the
prototype collector's receipts.

| Matched BC practice, seeds 0–3 | Public points | Completions | Enforced stops |
|---|---:|---:|---:|
| Original action chunks | 12.86 | 1/8 | 7/8 |
| Flange- and slew-limited action chunks | 0.00 | 0/8 | 8/8 |

Do not enable the optional BC limiter in the submission manifest. Its motion
caps did not stop contact-related limit violations on this checkpoint.

### Camera-only pose milestone

The first three-view regressor trained on 4,608 scenes from the separate synthetic
compositions (13,824 triplets, 6,000 updates × 64, 258.30 s on NVIDIA A10 with data
loading). It was evaluated on 192 public/mock scenes from seeds 9000–9023.

| View pair | Part | Position median / p90 (mm) | Axis median / p90 (deg) | Detection recall | Detection precision |
|---|---|---:|---:|---:|---:|
| Current, home | Bolt | 72.54 / 232.25 | 83.35 / 120.04 | 63/180 | 75.9% |
| Current, home | Nut | 56.69 / 207.87 | 1.18 / 89.23 | 31/72 | 13.0% |
| Current, home | Washer | 43.66 / 123.80 | 0.69 / 2.10 | 45/84 | 93.8% |
| Current, repositioned wrist | Bolt | 78.08 / 245.44 | 87.34 / 121.41 | 60/180 | 78.9% |
| Current, repositioned wrist | Nut | 70.49 / 223.93 | 1.73 / 89.63 | 33/72 | 13.9% |
| Current, repositioned wrist | Washer | 46.25 / 135.97 | 0.64 / 2.05 | 54/84 | 90.0% |
| Goal | Bolt | 49.12 / 329.76 | 68.85 / 152.60 | 97/180 | 68.3% |
| Goal | Nut | 28.56 / 65.75 | 0.66 / 1.31 | 53/72 | 27.5% |
| Goal | Washer | 19.12 / 152.69 | 0.59 / 2.61 | 64/84 | 76.2% |

Position and axis errors include all labeled instances in the learned SKU vocabulary,
even below detection threshold. Recall also counts unsupported target instances.
Clutter SKUs were not ignored in this first run, so reported precision can be
pessimistic. Nut and washer errors are unsigned normal angles, not in-plane yaw.
The raw report is `v13-poses-r1/pose-model/pose.json` on the private volume.

The errors exceed the roughly 2–2.5 mm insertion clearances by an order of magnitude,
and the repositioned-wrist images did not improve error. This is not evidence that
the wrist fails up close: those frames use interposed arm poses without held fasteners,
not labeled post-grasp or insertion approaches. Next, use per-view instance keypoints
with camera projection and trained near-contact wrist views before tuning motion.

The calibrated keypoint v2 estimator used 4,608 training scenes with home, held,
pre-insert and goal views, plus 192 held-out scenes. The corrected keypoint
reconstruction scored all 32 repetitions on A10G without protocol failures:

| Candidate | Data size | Train time / GPU | Public points | Mock points | Completion % | `/act` p95 | Load seconds | Peak memory |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Camera pose v2 | 4,608 training scenes | 287.13 s / CUDA | 0.00 | 0.17 | 0% (0/32) | 5.2 ms | 3.89 s | 2,746 MiB |

The report is `v13-keypoints-r2/pose-model/evaluations/run-5qnj16sb/result.json`
on the private Modal volume.

### Matched-data Modal pilot

All three policies trained on the same 13 retained public-task demonstrations (4,494
frames from seeds 100–107, 9 full and 4 partial), with 1,000 optimizer updates at batch 64.
Each then ran the full 32-repetition suite on NVIDIA A10: eight tasks, seeds 9000–9003,
1,200 steps and a 90 s /act budget. **No policy completed a repetition.** This tests a
small public-only training set; it does not measure the architectures' potential with
training coverage of the mock skills.

| Candidate | Training data | Train wall time | Public mean | Mock mean | /act p50 / p95 | Median / max ready | Peak sandbox VRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| [BC](https://modal.com/apps/zeroshot/main/ap-V4janHTX75wXQIUI3tbWPb) | 13 demos / 4,494 frames | 24.68 s | 0.016 | 0.012 | 13.1 / 14.4 ms | 2.82 / 4.45 s | 2,702 MiB |
| [Goal-CNN](https://modal.com/apps/zeroshot/main/ap-psZXlnFyNO9LwcCBpHuLvg) | same | 41.08 s | 0.043 | 0.086 | 22.4 / 24.0 ms | 2.82 / 5.00 s | 2,701 MiB |
| [Goal-attention](https://modal.com/apps/zeroshot/main/ap-V4janHTX75wXQIUI3tbWPb) | same | 39.22 s | 0.454 | 0.003 | 23.1 / 24.9 ms | 2.83 / 4.97 s | 2,705 MiB |

Training time is the training process wall time including data loading, validation and
export; it excludes recording and the weighted self-test. Ready is process launch to
/readyz. GPU samples include the renderer; policy peak CPU RSS was unavailable on Modal.
Maximum cumulative /act time in a repetition was 4.17 / 7.01 / 7.26 s in table order.
The weighted self-tests passed, and there were no episode protocol failures. However,
32 / 30 / 23 repetitions would have exceeded at least one real-arm safety limit with
stopping enabled: judged-sim telemetry is not evidence of real-arm safety.

| Task | BC (completed / mean points) | Goal-CNN (completed / mean points) | Goal-attention (completed / mean points) |
|---|---:|---:|---:|
| `bolt_to_tray` | 0/4 · 0.000 | 0/4 · 0.085 | 0/4 · 0.765 |
| `bolt_and_nut_to_fixture` | 0/4 · 0.031 | 0/4 · 0.000 | 0/4 · 0.144 |
| `mock_m24_hole_decoy` | 0/4 · 0.000 | 0/4 · 0.000 | 0/4 · 0.000 |
| `mock_m36_then_m24` | 0/4 · 0.000 | 0/4 · 0.101 | 0/4 · 0.000 |
| `mock_washer_over_hole` | 0/4 · 0.000 | 0/4 · 0.000 | 0/4 · 0.000 |
| `mock_washer_on_standing_bolt` | 0/4 · 0.000 | 0/4 · 0.000 | 0/4 · 0.000 |
| `mock_bolt_on_washer` | 0/4 · 0.069 | 0/4 · 0.381 | 0/4 · 0.016 |
| `mock_bolt_standing_tray` | 0/4 · 0.000 | 0/4 · 0.030 | 0/4 · 0.000 |

Raw artifacts are in the private `zeroshot-eval-artifacts` volume under
`v13-pilot/<architecture>/result.json`. These mock results do not measure official hidden tasks.

### Round 2 training runbook

The separate training generator produces 18 compositions spanning six skill families. It
adds extra goals, changes parts or seats, randomizes positions and yaw, and varies clutter,
ordering and spawn swapping. Neither the six mock definitions nor their seeds are used
for training. See [the Modal runbook](../infra/README.md#synthetic-training-and-h100) for
parallel CPU DART collection and the matched H100 and held-out evaluation commands.

| H100 preflight (not a score) | Data | Updates × batch | Train wall | Loop samples/s | Sampled VRAM | Mean GPU util |
|---|---|---:|---:|---:|---:|---:|
| Goal-CNN, BF16 / TF32, cached `uint8` | Pilot, 13 demos | 20 × 256 | 13.73 s | 3,030 | 6,265 MiB | 8.9% |

The short run passed the weighted self-test. GPU utilization is sampled across the training
process, including initialization and data load; it does not measure steady-state utilization.
At [Modal's public H100 rate](https://modal.com/pricing), GPU-only time during the measured
training process was about $0.015, excluding warmup, self-test, CPU, RAM and volume charges.

### Isaac Sim path-tracing follow-up

Keep MuJoCo as the source of expert trajectories and contact labels. First test Isaac Sim
as a renderer for replayed scene states; changing physics and rendering together would make
any transfer result hard to interpret. [Isaac Lab's container guidance](https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html)
describes the Isaac Sim backend. Use an RTX-capable worker with Vulkan/graphics driver
support (for example, L40S), not an H100 training worker. This CPU VM has no GPU devices.

For the pilot, export a few trajectories with object and link poses, camera intrinsics and
extrinsics, and timestamps. Import them into a version-pinned Isaac Sim stage. Render
the same frozen states in [RTX Real-Time 2.0 and RTX Interactive (Path Tracing)](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer.html).
Verify camera framing, object scale, and the wrist pose before scaling. Compare throughput
and cost per usable three-view timestep at a few sample counts, with fresh accumulation
after each state change. Use real-time for current-frame scale and consider path tracing
for goal images or an ablation subset only if it improves held-out transfer.

For the agent consuming the data, keep render metadata (image/config version, mode,
sample count, camera calibration, and seed) linked to the original actions rather than
relabeling the trajectory. Package a tiny example with the three current views, three
goal views, proprioception, instructions and aligned actions on the team volume;
do not put rendered datasets in Git. Isaac rendering was not run or visually verified here.

**MuJoCo asset proof.** [ProjectSim SimReady Hardware](https://huggingface.co/datasets/projectsim/simready-hardware)
is CC BY 4.0. At revision `827f45cdffe63ae699351fdba58c50de73e4d40a`, the
`bolt_iso4017_m30x3p5_l100_stainless_steel` package supplied a matching M30×100 render
mesh (12,264 vertices; 24,524 triangles) with separate collider guides and a
`UsdPreviewSurface` material. [The optional probe](../infra/README.md#simready-hardware-rendering-probe)
rendered that mesh in MuJoCo 4.0.1 and in Mitsuba with the USD material values. The
MuJoCo image showed the threads and silhouette. The path-traced image added metal
reflections and softer contact shadows; both were visually inspected. This was a single
static bolt, not a full competition scene or evidence of improved transfer. Keep the
engine colliders and actions unchanged: steel mass and friction are not interchangeable
with the contest's printed fasteners.

### π0.5 feasibility

[π0.5](https://arxiv.org/abs/2504.16054) targets cross-embodiment generalization in new
households; that's evidence for semantics and task transfer, not for zero-shot UR12e joint
deltas or fastener insertion. The public base predicts 32-wide actions at horizon 50, with
10 denoising steps. Retain the expert's 7-value UR12e targets, map the cameras explicitly,
and fit the LeRobot quantile processors using only the training split. Pad or mask chunk
targets at episode ends; adapt the output feature to seven actions and verify denormalization
before evaluating motion. The sim recorder currently stores 96×54 observations; regenerate
training frames at the VLA's 224×224 input resolution if insertion precision is a goal.
Start with frozen visual features and action-expert tuning or LoRA; only schedule full
training if a small fit and closed-loop pilot justify it. Neither fixed-view pretraining
nor the real dataset adds demonstrations of the missing washer or standing skills.

The inference probe uses the public checkpoint and the [OpenPI SentencePiece tokenizer
asset](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model), then loads them
from local paths in a Modal worker with outbound networking blocked. It decodes all three
judge JPEGs and runs native generation; neutral state tokens and no-op actions make this a
timing probe, **not** a zero-shot score. A 16-step execution prefix allows 75 calls in
1,200 steps (1.2 s/call average); a four-step prefix allows 300 calls (0.3 s/call).

The [Modal v13 probe](https://modal.com/apps/zeroshot/main/ap-yI7bWh8iTbLoj8V2IEQS4Z)
loaded the pinned checkpoint strictly on an NVIDIA A10 with BF16 model precision and the
default 10 denoising steps. Policy ready took **149.68 s** (model/tokenizer phase
**115.68 s**); model tensors occupied **8,923 MiB** after load and sampled sandbox GPU
peak was **10,105 MiB** including the renderer. For 20 timed calls after three warmups,
/act p50/p95 were **299.9/312.7 ms**; total was **6.026 s**. The observed mean projects to
**22.6 s at 16 steps/call** and **90.4 s at four steps/call** for a max-length repetition.
That leaves no timing margin for frequent four-step replanning on A10. The longer prefix
fits the timing budget by projection, but has not been tested for closed-loop insertion
accuracy; the short probe was not run on the judge's Blackwell GPU. Keep π0.5 fourth: the
timing is workable for a long prefix, but UR12e adaptation, normalization and goal handling
must be validated before it can displace either lightweight candidate.

The closed-loop rank-16 LoRA pilot used 187 successful 224×224 demonstrations,
300 H100 updates, and the same scored public and mock harness on an NVIDIA RTX
PRO 6000 Blackwell Server Edition. All 32 repetitions scored without protocol
failures; the maximum cumulative `/act` time was 12.473 s against a 90 s budget.
Public points were 0.053 versus Goal-CNN's 13.02, and no task completed. The
pilot used a smaller dataset than Goal-CNN, so this is not an equal-data
architecture comparison. Do not scale up or submit this pilot. The report and
the Gemma terms and notice are in the private `v13-pi05-lora-r1/pi05-pilot`
artifacts; redistribution is unconfirmed.

### H100 training notes for agents

**Do not move the tiny models to H100 by default.** In the NVIDIA A10 Modal v13 pilot, all three
used 13 retained episodes, 4,494 frames, batch 64 and 1,000 optimizer updates. Timed
training loops (including final validation, excluding process launch/model export) were
15 s for BC and 29 s each for goal-CNN and goal-attention: about 4,270 and 2,210 sampled
training examples/s, respectively, counting repeated samples. No H100 or H100 spend was
measured. Get a learning signal on L4/A10G and fix demo coverage before buying throughput.

If π0.5 or a larger model needs H100:

1. Start from the same v13 digest and cached local checkpoint; use a training-only
   `gpu="H100"` Modal worker and keep evaluation on L4/A10G. Use BF16 (`--policy.dtype=bfloat16`
   for LeRobot), train only the action expert first (`--policy.train_expert_only=true` for
   π0.5), and measure peak allocated/reserved VRAM. Start with microbatch 4 and sweep
   8/16 if they fit; keep the effective batch and sample budget fixed when comparing
   configurations. Enable `--policy.gradient_checkpointing=true` only if capacity
   requires it; it trades additional compute for memory. Try full tuning only after
   action-expert-only or LoRA results justify it; published OpenPI full-tuning use is >70 GB.
2. Keep JPEG/MP4 decode out of the optimizer loop: pre-resize and shard contiguous
   uint8 observations into the private volume, cache on worker-local storage, and transfer
   with pinned batches and `non_blocking=True`. Start at 4–8 persistent loader workers for
   a sufficiently provisioned CPU worker if streaming data. The current lightweight
   trainer already loads its small `.npz` data into RAM; for that case benchmark a
   GPU-resident uint8 dataset before adding workers. Profile before adopting GPU decode.
3. For remaining FP32 operations benchmark
   `torch.backends.cuda.matmul.fp32_precision = "tf32"` and
   `torch.backends.cudnn.conv.fp32_precision = "tf32"`. Try `torch.compile` only after
   fixed-shape eager training is stable; compare warm throughput **and** total wall time
   with compile startup included. Keep checkpoint export/load and the weighted offline
   self-test in the comparison.
4. Log GPU metrics during each timed run, for example:
   `nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw --format=csv -l 1`.
   Exclude warmup from steady-state samples/s but record cold start, validation and
   export separately. Report elapsed billable GPU/CPU/RAM time and actual Modal
   cost/run together with validation and held-out completion. Compare equal-data runs
   before scaling batch, and stop the worker if the input pipeline starves the GPU.

### Next and overnight

**Do not submit any of these checkpoints.** The matched-data pilot produced zero completions;
neither the small mock partial-point lead for goal-CNN nor the small public-point lead for
goal-attention is a promotion signal. Spend the next block on reusable primitives,
not larger backbones. First make the privileged expert
reliable for washer-over-hole, bolt standing, then washer/bolt stacks; add pose/phase and
recovery labels, collect v13 goal-conditioned demos from a different synthetic pack, and retest
goal-CNN as the cheaper first iteration, with goal-attention as a matched-data comparison.
Gate any promotion on mock completion, public non-regression, safety telemetry and a weighted
self-test inside the offline loader. Aim for a submission candidate with
bounded short insertion/recovery actions and confirmed model/package availability.
