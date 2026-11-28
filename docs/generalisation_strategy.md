# Reality Check generalisation strategy

**Date:** 28 November 2026  
**Scope:** public contestant pack, public simulator/tasks, official demonstration dataset, Kaedim SimReady assets, public research, and the team's existing audit/experimental branches.  
**Compliance boundary:** this report does not access or infer from private organiser repositories, hidden task packs, hidden seeds, or hidden per-repetition outputs. It also recommends against using repeated submissions to probe hidden-task identity. Hidden-task hypotheses are probabilistic inferences from public interfaces and assets only.

---

## 1. Executive summary

The hidden evaluation is unlikely to be arbitrary robotics. The public rules and engine strongly constrain it to **compositions of fastener manipulation primitives on the same fixture**: bolts, nuts, washers, tray, three round bores, three hex pockets, decoys, ordering, start-pose variation, and instruction/goal-image grounding. The most important evidence is that the public tabletop schema implements four mechanisms that the two public tasks do not exercise: a washer centred over a hole, a washer threaded onto a standing bolt, a bolt inserted through a washer into a hole, and a bolt standing in the tray [tabletop schema](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/engine/rc_engine/tasks/tabletop.py). Those mechanisms, plus unused bolt/nut sizes, are the best guide to the hidden distribution — but they must be treated as a **capability prior**, not as exact task predictions.

The highest-value strategy is therefore:

1. **Train for the whole public task grammar, not for six guessed tasks.** Cover all sizes, seats, relations, orderings, decoys, variants and start poses with synthetic demonstrations.
2. **Use the goal images.** They are episode-specific, fixed, and show the finished scene from all three views on every step [API](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/docs/api.md). Ignoring them discards the densest hidden-task specification.
3. **Prioritise completion and recovery before precision or speed.** A completion scores at least 70; every non-completion scores below 15 [scoring rules](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/contestants/RULES.md). Hidden tasks are 75% of total score.
4. **Use π₀.₅ as the primary planned backbone only after fixing data and goal-conditioning.** It brings broad semantic/visual transfer [π₀.₅ paper](https://arxiv.org/abs/2504.16054), but it does not natively solve UR12e joint-delta control or six-image goal conditioning.
5. **Keep a lightweight goal-conditioned policy as a control and fallback.** It trains in minutes, exposes data problems quickly, and provides a latency baseline. Do not let a larger model win by default; select on closed-loop completion.
6. **Treat FLUX 3 Action as a gated alternative.** It is architecturally promising because it models actions and future visual outcomes jointly [FLUX 3 Action docs](https://docs.bfl.ai/flux_3/flux3_action_overview), but adaptation, licensing, memory and latency risks are materially higher.

The immediate bottleneck is not model capacity. It is **coverage of contact-rich, relational and recovery states**, plus precise use of goal images. The official real dataset is valuable but insufficient: it contains 90 episodes / 22,410 frames over only three primitive labels, no goal images, no explicit size/seat annotations, no failure/recovery training distribution, and action targets that are next measured absolute joint positions rather than commanded joint deltas [dataset card](https://huggingface.co/datasets/w3joe/reality-check-dataset).

---

## 2. What the public rules imply about the hidden distribution

### 2.1 Hard constraints

From the official [rules](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/contestants/RULES.md) and [API](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/docs/api.md):

- A judged run is **6 tasks × 4 repetitions**. Two public tasks come first; four hidden tasks carry **75%** of the total.
- Hidden task IDs are anonymous `"1"`–`"4"`; branching on them is allowed but uninformative.
- Every task uses parts from the public package, including parts unused by public tasks.
- Instructions use part kind, size, or unambiguous position; never colour or material.
- Each step includes the instruction, three current views and three goal views.
- Some judged repetitions vary the scene beyond public practice ranges.
- The control interface is joint deltas at 20 Hz, maximum ±0.05 rad per joint per step, with optional chunks of 1–16 actions.
- A repetition lasts at most 1,200 control steps; the cumulative `/act` wall-time budget is 90 s.

### 2.2 The task grammar is visible even though the tasks are hidden

The public tabletop engine validates hidden task packs with the same JSON schema. A task may contain [tabletop.py](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/engine/rc_engine/tasks/tabletop.py):

- 1–4 task parts;
- goals in the tray, round bores, or hex pockets;
- seed-dependent variants;
- spawn swapping;
- decoys excluded from seats;
- optional ordering;
- nuts starting flat or on edge;
- bolts starting lying, standing, or leaning;
- washer goals over holes;
- washer-on-standing-bolt goals;
- bolt-through-washer-in-hole goals;
- pose-constrained standing-bolt-in-tray goals.

This is unusually strong evidence about the hidden task space. It does **not** reveal the selected instances, but it reveals what the organisers built machinery to evaluate.

### 2.3 Geometry makes precision a central requirement

The fixture dimensions are public [fixture spec](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/engine/rc_engine/assets/fixture/fixture_v3.json). Approximate clearances and scoring tolerances are:

| Goal geometry | Physical radial clearance | Pass tolerance used by scorer | Ideal band for full quality |
|---|---:|---:|---:|
| M16 bolt in 20 mm bore | 2.0 mm | about 3 mm axis error | about 0.75 mm |
| M24 bolt in 28 mm bore | 2.0 mm | about 3 mm axis error | about 0.75 mm |
| M30 bolt in 35 mm bore | 2.5 mm | about 3 mm axis error | about 0.75 mm |
| Nut in matching hex pocket | 2.5 mm radial | about 3.5 mm centre error | about 0.875 mm |
| M33 washer over a hole | — | 5 mm centre error | 1.25 mm |

The ideal band is 25% of the pass tolerance [score.py](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/engine/rc_engine/score.py). Completion is possible with lower precision, but high scores require sub-millimetre visual/control alignment. This is beyond what a generic VLA should be expected to do zero-shot.

---

## 3. Ranked hidden-task hypotheses

The percentages below are **subjective probabilities that the category appears at least once among the four hidden tasks**. They are not mutually exclusive and should not sum to 100%. They exist to prioritise coverage, not to guess exact tasks.

| Rank | Category | Approx. likelihood | Confidence | Evidence | Main uncertainty |
|---:|---|---:|---|---|---|
| 1 | **Alternate-size bolt insertion with decoys** | 60–80% | High | Three bolt sizes and three bores exist; only M16 insertion is a public target. M24 is already a public decoy and M30 is otherwise only a tray object. Rules explicitly say hidden tasks use parts unused publicly. Instructions may distinguish by size or position. | May be embedded in a multi-part assembly rather than a standalone task. M24 can physically fit the largest bore, so wrong-seat/decoy logic matters. |
| 2 | **Alternate-size nut placement, possibly ordered** | 55–75% | High | Three hex pockets exactly match M24/M30/M36 nuts; only M30 is a public target. M24 and M36 are otherwise unused as targets. Ordering is implemented and scored but public task order is not enforced. | Organisers may combine nuts with bolts rather than use a nut-only task. Visual distinction of same-colour nut sizes is hard, especially at 640×360. |
| 3 | **Multi-part ordered or unordered fixture assembly** | 55–70% | High | Schema supports up to four parts/goals, `ordered`, decoys, spawn swap, and seed variants. Public combined bolt+nut task demonstrates composition but does not enforce order. Hidden tasks are the natural place to test instruction order and state memory. | If hidden tasks are intended as isolated skill tests, multi-part composition may be less prevalent. Exact ordering semantics may differ. |
| 4 | **Washer centred over a bore** | 45–65% | Medium-high | Dedicated washer-over-hole success geometry and tolerance exist. The M33 washer is public only as a tray object; its inner diameter is physically meaningful around an M30 bolt. | Could appear only as the first stage of the harder bolt-through-washer assembly rather than a standalone task. |
| 5 | **Bolt inserted through a washer into a bore** | 35–55% | Medium-high | The schema has a specific `on` relation requiring the washer over the same hole and the bolt head resting on it. This is bespoke machinery, not generic pick-and-place. | This is contact-rich and difficult; organisers may consider it too hard or reserve it for one differentiator task. |
| 6 | **Washer threaded onto an upright bolt** | 30–50% | Medium | The schema supports a goal without a seat: washer around the shank of a bolt that starts standing, resting on its head. Again, this is highly specific machinery. | Very niche and physically fiddly; may exist in the engine for completeness or internal testing rather than scoring. |
| 7 | **Pose-constrained tray placement, especially standing bolt** | 25–45% | Medium | A tray goal may require a bolt standing on its head. Public tray placement accepts any pose, so this is a distinct hidden capability. | May be too close to the public tray task unless pose precision is important. |
| 8 | **Seed-dependent variants, spawn swaps, and positional references as cross-cutting variation** | 70–90% | High | Both public tasks already use parity variants or spawn swapping; schema supports 2–4 variants. Instructions may use size or unambiguous position. | This is not a standalone category. It is a likely property of whichever hidden categories appear. |
| 9 | **Simple tray relocation of a novel target** | 10–25% | Low-medium | Tray is a valid seat for any part, and easy control tasks can separate partial policies. | Too close to public `bolt_to_tray` to be a strong hidden differentiator. |
| 10 | **Out-of-family manipulation, custom fixture, or cup/bench tasks** | <10% | Low | The engine retains older task families and supports pack assets. | Official rules repeatedly frame the event around the fastener kit/fixture and say all tasks use package parts. Treat as very unlikely. |

### Interpretation

The most defensible prediction is **not** “the hidden tasks are these four exact mock tasks.” It is:

> Hidden tasks are probably fastener assembly compositions that recombine insertion, hex placement, washer alignment, relational stacking, pose control, ordering and decoy avoidance using part sizes not fully exercised publicly.

The team's existing [mock task suite](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/blob/ed5f297d270ede4e3b84a596043fb8c1c0b9530f/infra/mock_tasks/suite.json) is therefore directionally appropriate. I validated that this suite loads through the public pack loader; all six mock task definitions are schema-valid. It should still be expanded and split into development/confirmation suites to reduce self-overfitting.

---

## 4. Fundamental capabilities shared across plausible tasks

These capabilities matter regardless of which exact hidden tasks were chosen.

| Capability | Why it is fundamental | Hidden-task relevance | Current risk |
|---|---|---|---|
| **Object identity, size and position grounding** | All parts are grey and differ only in geometry; instructions use kind/size/position. | Distinguish M16/M24/M30 bolts, M24/M30/M36 nuts, washer sizes, decoys and positional references. | High: public dataset labels are broad and do not annotate size. |
| **Goal-image spatial conditioning** | Goal views depict the exact final scene, variant, fixture pose and lighting. | Resolves seat identity, object relations, order outcome, pose constraints and decoy-free final state. | Very high: the current main BC policy explicitly ignores goal views. |
| **Shape- and pose-dependent grasping** | Bolts can lie, stand or lean; nuts can lie or stand on edge; washers are thin annuli. | Grasp selection must adapt to object geometry and initial pose. | Medium-high: real data covers primitive successful grasps but little explicit pose diversity metadata. |
| **Reorientation and stable transport** | Parts often must be vertical or flat at release even if grasped differently. | Bolt insertion, upright tray pose, washer threading, hex alignment. | High: demonstrations are final-state successes but do not label regrasp/reorientation phases. |
| **Millimetre-level visual alignment** | Full quality requires sub-millimetre-to-millimetre placement. | All bore/pocket/washer goals. | Very high: generic VLA features and 96×54 training frames are too coarse. |
| **Contact-rich insertion and correction** | Peg-in-hole clearances are about 2–2.5 mm radial; contact and jamming are expected. | Bolt insertion, bolt-through-washer, washer threading. | Very high: selected real dataset is success-only; contact recovery is nearly absent. |
| **Release, rest and hold control** | Success requires release, rest and a six-step hold. | Every task. | Medium: policies often optimise motion, not post-release stability. |
| **Sequencing and state memory** | Ordered tasks only credit placements in order. | Multi-part assemblies and bolt-through-washer. | High: language-only keyword features cannot represent order. |
| **Decoy avoidance** | A decoy in a seat zeroes the repetition. | Alternate-size insertion and nut placement. | High: requires both object recognition and seat reasoning. |
| **Recovery from slips, missed grasps and partial placements** | Compounding error is the main BC failure mode; completion cliff is severe. | All hidden tasks, especially contact-rich ones. | Very high: raw failed recordings exist but are excluded from the participant selection. |
| **Visual robustness** | Hidden starts and scene variation exceed public ranges. | Camera jitter, fixture motion, lighting, rooms, clutter. | Medium-high: simulator provides variation, but training must sample it broadly. |
| **Latency-aware control** | 90 s `/act` budget strongly penalises slow inference. | Long chunks in free space, short chunks near contact. | High for π₀.₅ and especially FLUX if unmeasured. |

---

## 5. Dataset audit and coverage gaps

### 5.1 Official real-world dataset

The [official dataset card](https://huggingface.co/datasets/w3joe/reality-check-dataset) describes a LeRobot v3 dataset at 20 Hz with left/right/wrist 640×360 RGB streams. The local participant release contains:

| Split | Episodes | Frames | Mean duration | Notes |
|---|---:|---:|---:|---|
| Tray placement | 47 | 11,548 | 12.3 s | 36 bolt tray episodes and 11 washer-or-small-nut tray episodes |
| Bolt insertion | 18 | 5,246 | 14.6 s | All labelled bolt-to-round-hole |
| Nut hex placement | 25 | 5,616 | 11.2 s | All labelled nut-to-hex-pocket |
| **Total** | **90** | **22,410** | — | 59 JSON demonstrations + 31 MCAP policy rollouts |

Additional audit findings:

- The conversion config states that `action[:6]` is the **next measured absolute joint position**, while `action[6]` is the current gripper command. It is not a captured commanded joint-delta stream.
- Computed on the local parquet files, the absolute next-current joint difference is usually within the competition clamp: the 99th percentile across joints is about 0.048 rad for bolt insertion and below 0.04 rad for the other tasks. Only about 0.37% of all joint steps exceed 0.05 rad, concentrated in wrist joint 6. The actions are therefore physically plausible as delta targets after conversion, but they remain achieved-motion proxies.
- The participant selection is success-heavy. Joining `conversion_provenance.json` to the public classification audit shows all 90 selected recordings are annotated `task_success`; failed, idle, partial, mixed, human-reset and technical-invalid recordings were rejected or left for review.
- The raw audit contains 157 recordings: 93 structurally valid, 42 rejected, 22 review. The initial exclusions are meaningful data-quality evidence, not noise to casually reintroduce.
- There are **no goal images** in the real dataset.
- There are **no explicit part-size, target-seat, initial-pose, grasp-phase, or recovery annotations**.
- Camera streams are independently timed and resampled to a common grid; this is not hardware synchronisation.
- Video is H.264 CRF18 and lossy. This is useful robustness evidence but not identical to deterministic simulator JPEG frames.
- No dataset licence is specified on the card. Use it because it is organiser-provided, but do not redistribute raw data in the model repository.

### 5.2 Coverage matrix

| Capability | Real dataset coverage | Public simulator coverage | Gap severity |
|---|---|---|---|
| Bolt grasp/transport/insertion | Moderate: 18 insertion episodes, 36 bolt tray episodes | Public tasks cover M16 insertion and M30 tray | Medium |
| Nut grasp/hex placement | Moderate: 25 episodes | Public target only M30 nut | Medium |
| Washer flat grasp/tray | Low-moderate: 11 small-round-part tray episodes | M33 washer tray variant | Medium |
| Alternate part sizes | Unknown/unlabelled | Fixture/assets support all sizes | **Very high** |
| Goal-image conditioning | **None** | Available in simulator | **Very high** |
| Multi-part sequencing | None | Public combined task but unordered | **High** |
| Ordered execution | None | Not exercised publicly | **High** |
| Washer over bore | None | Supported, untrained | **Very high** |
| Washer on standing bolt | None | Supported, untrained | **Very high** |
| Bolt through washer | None | Supported, untrained | **Very high** |
| Standing bolt in tray | None | Supported, untrained | **High** |
| On-edge nut grasp | Unknown/unlabelled | Public task can spawn on-edge nuts | Medium-high |
| Recovery from failed grasp/insertion | Effectively absent in selected data | Existing DART pipeline can create it | **Very high** |
| Decoy avoidance | None explicit | Public bolt decoy exists | **High** |
| Fixture/camera/lighting variation | Minimal: fixed real cell | Public simulator randomises | Medium |
| Real visual appearance | Strongest available evidence | Sim is deterministic MuJoCo | Medium for final, lower for sim leaderboard |

### 5.3 Existing team audit/experiment state

The team already has a substantial research branch with a [generalisation research note](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/blob/ed5f297d270ede4e3b84a596043fb8c1c0b9530f/docs/research.md), a schema-valid six-task mock suite, a [training-only composition generator](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/blob/ed5f297d270ede4e3b84a596043fb8c1c0b9530f/infra/training_pack.py), and a privileged DART-style expert pipeline. Important results from that branch:

- A privileged expert solves several mock skills but remains unreliable on bolt-through-washer insertion, confirming that this is a genuine capability gap rather than merely a learning problem.
- Lightweight policies trained on only 13 public-task demonstrations completed **zero** held-out repetitions. This does not invalidate the architectures; it shows that public-only coverage is grossly insufficient.
- The π₀.₅ timing probe on A10 was approximately 300 ms per inference. At 16 executed actions per call it projected to fit the `/act` budget; at four actions per call it had no margin on A10. This makes adaptive chunking and measurement on the judged GPU class essential.

The current main BC pipeline is useful scaffolding but not a generalisation solution: it downsamples to 96×54, ignores goal images, uses noun-keyword instruction features, and trains only public-task structure. Those are acceptable for a smoke test but structurally incapable of reliable size/order/relation grounding.

---

## 6. Synthetic demonstration strategy

### 6.1 Generate skills, not guessed hidden tasks

Use a MimicGen-inspired decomposition [MimicGen](https://arxiv.org/abs/2310.17596): object-centric segments are transformed to new scene configurations, physically executed, and retained only if successful. Here the segments should be:

1. visual search and approach;
2. pose-specific grasp;
3. lift and stabilise;
4. reorient in gripper where needed;
5. transport without collision;
6. coarse alignment to tray/hole/pocket/object;
7. fine alignment and insertion/placement;
8. release;
9. retreat and hold;
10. recovery from slip, misalignment, contact stall or dropped part.

Generate demonstrations across the complete public grammar:

- every bolt size into every physically valid bore, with matching and non-matching decoys;
- every nut size into every valid pocket, including loose-fit wrong-pocket traps;
- washer over every bore;
- washer on standing bolt;
- bolt through washer into bore;
- standing bolt in tray;
- one-, two-, three- and occasional four-part compositions;
- ordered and unordered versions;
- spawn-swapped positional references;
- seed-dependent variants;
- lying/standing/leaning bolts and flat/on-edge nuts;
- 0–4 clutter nuts/washers;
- instruction paraphrases using size, kind and position.

The existing training pack is a good start: 18 compositions across six skill families, explicitly disjoint from the mock suite. Extend rather than replace it.

### 6.2 Recovery data is as important as successful exemplars

Use two complementary methods:

- **DART-style noise injection** [DART](https://arxiv.org/abs/1703.09327): perturb expert execution while retaining corrective expert labels. The existing expert already supports this concept.
- **DAgger** [DAgger](https://proceedings.mlr.press/v15/ross11a.html): roll out the learned policy in simulation, identify states it visits, and relabel them with the privileged expert. Prioritise states immediately before failures.

Recovery scenarios should include:

- grasp offset by 2–10 mm;
- wrong initial grasp height or yaw;
- part rotated in gripper;
- bolt tip contacting the bore rim or chamfer;
- washer caught on bolt head or bore edge;
- nut rotated outside the hex fit;
- part dropped in tray but unstable;
- accidental contact with clutter or decoy;
- premature release and re-grasp.

Do not train on terminal failure trajectories as if they were successful. Use them only when the expert demonstrates a recovery or when they are relabelled correctly.

### 6.3 Recording schema

Every synthetic sample should store:

- three current views and three goal views at native resolution or the model's native input resolution;
- instruction and, separately, structured metadata for auxiliary supervision;
- joint positions/velocities, gripper opening, palm pose;
- commanded joint-delta labels in exact v3 semantics;
- gripper target labels;
- episode/seed/task/variant identifiers;
- phase labels and privileged object/seat poses for auxiliary losses;
- success/failure and recovery outcome;
- rendering and randomisation metadata.

Keep privileged metadata out of the inference path. It is free supervision during training.

### 6.4 Resolution and spatial precision

Do not train final insertion policies at 96×54. At that resolution millimetre-level fixture features are badly aliased. Recommended minimum:

- lightweight spatial policy: 192×108 or better;
- π₀.₅: its native 224×224 input, as noted in the existing research branch;
- auxiliary object/seat pose targets from simulator state to preserve spatial precision even when pixels are resized.

### 6.5 Dataset size and mixture

A practical first collection is **640–1,000 successful episodes**, following the existing 20-composition × 32-seed design, then scale to **2,000–5,000** only if validation improves. A reasonable skill-weighted starting mixture is:

- 35–40% contact-rich insertion/hex/washer relational goals;
- 20% recovery and correction states;
- 15% multi-part/order/decoy compositions;
- 15% tray and pose-constrained tray goals;
- 10–15% public-task regression coverage.

Balance by **skill and phase**, not just episode count. Insertion terminal alignment should be oversampled because it is short in time but decisive in score.

---

## 7. Domain randomisation and augmentation

### 7.1 Highest-priority randomisation for the hidden simulation

The judged hidden tasks run in the same simulator family, so task/scene coverage matters more than photorealism for leaderboard score.

1. **Task composition randomisation:** sizes, seats, order, decoys, variants, relations, spawn poses, clutter.
2. **Fixture and spawn geometry:** at least the public ±4 cm / ±15° fixture variation, plus moderate margin beyond it because the rules warn some judged scenes vary more.
3. **Camera geometry:** at least public ±1.5 cm / ±1.5° tripod jitter, plus a modest expanded range. Do not hard-code extrinsics.
4. **Lighting and rooms:** all four rooms, light azimuth/elevation/intensity/colour temperature/ambient variation.
5. **Instruction paraphrases:** synonyms, reordered clauses, size-only and position-only references, consistent with the public instruction style.
6. **Goal/current pairing:** goal images must be generated for the exact same episode variant, fixture pose and lighting.

### 7.2 Use the Kaedim/SimReady assets for coverage, not false realism

The contest fastener meshes and three non-real-cell rooms come from [SimReady Hardware](https://huggingface.co/datasets/projectsim/simready-hardware), pinned at revision `827f45cdffe63ae699351fdba58c50de73e4d40a` and licensed CC-BY-4.0. The conversion notes matter [fastener VENDORED notes](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/engine/rc_engine/assets/fasteners/VENDORED.md):

- Source assets are ISO/DIN hardware in several metal/material variants, but the contest parts are grey printed PLA at an estimated 680 kg/m³. Do not train on steel/brass mass or friction as if it were contest dynamics.
- Cosmetic threads remain in visual meshes; colliders are simplified primitives/hulls. Visual thread detail is therefore not a reliable contact cue.
- The workshop, office and industrial bay are converted, decimated and approximated for MuJoCo; the fourth room is the organiser's real-cell capture [room conversion notes](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/engine/rc_engine/assets/rooms/VENDORED.md). Use all of them for background/lighting robustness, but do not invest heavily in matching photorealistic PBR before fixing task coverage.
- The full SimReady library has many more sizes and materials than the contest uses. Extra sizes may be useful for pretraining object-shape invariance, but final training should concentrate on the seven task parts plus M12–M20 clutter because the rules restrict tasks to the package.

A good use of the full asset library is **visual pretraining or auxiliary pose/shape supervision** across varied object sizes and materials. A poor use is indiscriminate dynamics randomisation across metals, which widens the wrong distribution for both simulation judging and the PLA real final.

### 7.3 Visual augmentation

Use geometrically conservative augmentation:

- small translations/crops that approximate camera jitter;
- brightness/contrast/exposure variation;
- white-balance variation within a narrow range;
- JPEG compression noise, blur and sensor noise;
- independent mild compression noise per camera;
- occasional frame dropout or temporal offset.

Apply correlated scene-level changes to current and goal images where the real generator would correlate them. For example, lighting and fixture pose are shared; JPEG artifacts may be independent. Avoid horizontal flips and large crops: the robot cell is not symmetric and they can reverse spatial semantics. Avoid strong colour augmentation because the task explicitly relies on grey shape/size rather than colour.

### 7.4 Dynamics randomisation

For the simulation leaderboard, exact MuJoCo dynamics are already available; dynamics randomisation is less valuable than task coverage. For real-arm robustness, randomise modestly:

- PLA mass/inertia within print-density uncertainty;
- friction and contact softness;
- actuator lag/gain and joint velocity noise;
- gripper closing speed/backlash;
- camera exposure and timing jitter.

Domain randomisation is a standard sim-to-real method because it trains policies across a distribution broad enough to cover reality [sim-to-real survey](https://arxiv.org/abs/2009.13303). Here it should be a secondary real-final measure, not the main hidden-sim strategy.

### 7.5 Auxiliary supervision

Cheap auxiliary labels from the simulator can substantially improve spatial representations:

- object class and size classification;
- object/seat 2D projections and depth ordering;
- 6D pose or keypoint regression;
- seat correspondence;
- phase classification;
- order/state prediction;
- success/failure outcome prediction.

This is consistent with the broad transfer lesson of π₀.₅: heterogeneous auxiliary prediction helps generalisation [π₀.₅](https://arxiv.org/abs/2504.16054). It is also aligned with VIMA's evidence that multimodal task specification benefits compositional generalisation [VIMA](https://arxiv.org/abs/2210.03094).

---

## 8. Model strategy: π₀.₅, FLUX 3 Action, and the missing goal pathway

### 8.1 π₀.₅ as the primary planned baseline

**Strengths**

- Co-trained across heterogeneous robot and non-robot data; strong evidence for open-world semantic transfer [π₀.₅ paper](https://arxiv.org/abs/2504.16054).
- Uses language, visual input, proprioception and continuous action generation.
- Public implementations exist in OpenPI/LeRobot; LeRobot documents action/state normalisation and fine-tuning paths [LeRobot π₀.₅ docs](https://huggingface.co/docs/lerobot/pi05).
- Existing team probe suggests inference may fit the budget when executing long enough action prefixes, at least on A10 by projection.

**Reality Check gaps**

1. **Goal images:** stock π₀.₅ does not have a separate three-view goal channel. Current left/right/wrist already consume the familiar camera inputs.
2. **Action semantics:** output must become seven-dimensional UR12e joint deltas plus absolute gripper target, clipped to the v3 contract.
3. **Action horizon mismatch:** native horizons do not map automatically to the runner's maximum 16 actions per response.
4. **Resolution/precision:** pretrained visual features may not preserve millimetre-level bore alignment without auxiliary spatial supervision.
5. **Tokenizer/licensing/packaging:** the tokenizer and derived weights must all be present in the public ungated model repository, and redistribution terms must permit it. OpenPI code being Apache-2.0 does not necessarily cover Gemma-derived weights or tokenizer assets.
6. **Latency:** long chunks fit the budget better but reduce closed-loop correction near contact.

**Recommended adaptation order**

1. Convert all training data to exact joint-delta targets and fit normalization only on the training split.
2. Start with action-expert-only or LoRA fine-tuning; freeze most visual/language weights initially.
3. Add goal conditioning before scaling full fine-tuning.
4. Use continuous action outputs and chunking; OpenVLA-OFT provides strong evidence that continuous actions, parallel decoding and chunking improve both speed and task performance in VLA adaptation [OpenVLA-OFT](https://arxiv.org/abs/2502.19645).
5. Execute adaptive prefixes: long in free space, short during alignment/contact.

### 8.2 Practical goal-conditioning options

Ranked by expected value:

| Option | Description | Benefit | Cost/risk |
|---|---|---|---|
| **A. Goal encoder + cross-attention adapter** | Encode goal left/right/wrist with a shared CNN/ViT and fuse into the action decoder. | Best spatial use of goal information; modular for π₀.₅ or a lightweight policy. | Requires architecture surgery and retraining. |
| **B. Paired current/goal composites** | Concatenate each current/goal view pair or create a difference/correspondence encoding. | Simple; preserves camera correspondence. | Resizing can lose precision; six views become three large composites. |
| **C. Structured goal parser** | Use a small vision model or classical/sim-trained detector to parse object/seat relations once per episode, then feed structured tokens/text to the VLA. | Cheap and interpretable; little latency after episode start. | Loses fine visual detail unless parser predicts geometry accurately. |
| **D. Extra π₀.₅ camera tokens** | Treat goal views as additional cameras. | Architecturally natural for a VLA. | π₀.₅ pretraining supports only a limited number of cameras; six views increase tokens, memory and latency. |
| **E. Ignore goal images** | Use instruction only. | Cheapest. | Unacceptable generalisation risk; current main baseline already does this. |

A hybrid is attractive: use **A or B for spatial detail** and **C for a compact task-state representation**. Octo is relevant evidence that generalist robot policies can be conditioned on language or goal images and fine-tuned to new observation/action spaces [Octo](https://arxiv.org/abs/2405.12213).

### 8.3 FLUX 3 Action as the alternative

**Strengths**

- A 7B world-action model trained to predict action chunks and visual outcomes jointly [FLUX docs](https://docs.bfl.ai/flux_3/flux3_action_overview).
- DROID embodiment already uses three camera views composited into a canvas and robot state, superficially close to the Reality Check observation shape.
- Joint video-action training may capture contact dynamics and outcome prediction better than a purely reactive VLA.
- Official contestant-pack KSI-030 says an official SO-101 checkpoint loaded and produced a finite synthetic action on the judged RTX PRO 6000 using NATTEN `flex-fna` [KSI-030](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/contestants/KNOWN-ISSUES.md).

**Risks**

- “Finite synthetic action” is not evidence of task performance, latency, or memory fit.
- The released embodiments use different robots, action dimensions and state conventions.
- It does not natively consume three additional goal views.
- Video/latent prediction multiplies compute at exactly the points where closed-loop visual feedback matters.
- The code, weights and license terms must be checked separately. The repository is Apache-2.0 code, while the documentation refers to the FLUX Kommunity License for the model; do not assume one covers the other before re-uploading weights.

**Gate before investment**

Run a fixed probe measuring load time, peak memory, p50/p95 inference, maximum contiguous runtime and output finite-ness on the exact 3-current/3-goal input representation. If it cannot sustain the required chunk rate with margin, do not fine-tune it. Visual-foresight-style model-predictive control is intellectually relevant [Visual Foresight](https://arxiv.org/abs/1812.00568), but full video rollout planning is probably too expensive for this deadline.

### 8.4 Lightweight control baseline

Even if the team intends to submit π₀.₅, retain a small goal-conditioned convolutional/transformer policy as a control:

- trains quickly enough for data debugging;
- can use spatial softmax or coordinate features, which are useful for millimetre spatial precision;
- provides a latency floor;
- isolates whether failures are data coverage or pretrained-model adaptation;
- can be submitted if the large model misses packaging/latency constraints.

Spatial correspondence methods such as Transporter Networks are relevant because they exploit spatial structure rather than relying on global embeddings alone [Transporter Networks](https://arxiv.org/abs/2010.14406). Diffusion Policy's receding-horizon design is likewise relevant for balancing temporal consistency with responsiveness [Diffusion Policy](https://arxiv.org/abs/2303.04137).

---

## 9. Contact-rich insertion strategy

Generic BC is weakest precisely where hidden tasks are most valuable. IndustReal shows that contact-rich assembly benefits from local correction, curricula and deployment-time error integration [IndustReal](https://arxiv.org/abs/2305.17110). In this contest there is no force sensor, but the policy can use:

- visual alignment error from wrist/side cameras;
- measured joint positions versus the internally tracked commanded target;
- stall or slow progress as a contact proxy;
- controlled retreat and re-approach behaviours learned from recovery demonstrations.

Recommended insertion behaviour:

1. approach above the seat with the correct orientation;
2. align visually in small increments;
3. lower until contact/stall;
4. use small lateral or rotational search motions;
5. retreat if error increases or the object tilts;
6. reobserve and retry rather than repeating the same failed action;
7. release only when stable and then hold/retreat gently.

This can be represented as learned recovery behaviour, a parameterized insertion skill, or a hybrid controller. Do not hard-code exact hidden task IDs or exact mock definitions; parameterized skills generalise.

---

## 10. Validation benchmark we are permitted to build

### 10.1 Principles

- Build tasks only from the public task schema and parts.
- Keep train, development-validation, and final-confirmation compositions/seeds disjoint.
- Use the official engine scorer; do not invent a proxy score.
- Rank checkpoints by **completions first**, then official points, precision, speed, latency and safety.
- Never tune repeatedly on the final confirmation suite.
- Do not use leaderboard submissions as hidden-task probes.

### 10.2 Development suite

The existing six mock tasks are valid and appropriate as a starting point:

| Existing mock | Capability tested |
|---|---|
| `mock_m24_hole_decoy` | alternate bolt size, decoy avoidance, spawn swap |
| `mock_m36_then_m24` | nut size discrimination, hex placement, enforced order |
| `mock_washer_over_hole` | thin annulus grasp, washer centering |
| `mock_washer_on_standing_bolt` | relational threading onto upright bolt |
| `mock_bolt_on_washer` | ordered washer/bolt stack, contact-rich insertion |
| `mock_bolt_standing_tray` | pose-constrained tray placement |

Extend it with at least:

| Proposed additional task | Capability tested |
|---|---|
| M30 bolt insertion with M16/M24 positional decoys | largest bore insertion, wrong-seat traps |
| M24 nut placement with M30/M36 decoys, unordered and ordered variants | smaller nut target, size/order grounding |
| Seed-dependent variant: target is M24 or M30 bolt | variant recognition from instruction/goal images |
| M33 washer over each of the three bores | seat generalisation rather than memorised coordinates |
| Three-part bolt + nut + washer assembly | long-horizon state tracking |
| Position-only reference task: nearer/farther target swaps by seed | spatial language grounding |
| Public-task regression pair | prevents hidden-mock improvement at public-task expense |

Use 4 repetitions per task at fixed seeds, matching judged shape. Keep seeds 9000–9003 for development only, consistent with the existing runbook.

### 10.3 Stress suite

Run the same or similar compositions under expanded variation:

- fixture pose beyond public range by a modest margin;
- tripod camera jitter beyond public range;
- maximum clutter;
- lighting extremes within plausible bounds;
- all rooms, especially the real-cell room;
- unseen instruction paraphrases;
- occasional JPEG compression/noise augmentation if using rendered training data.

### 10.4 Diagnostic controls

These are cheap and highly informative:

1. **Goal shuffle:** replace goal images with another episode's goal. Performance should collapse; if not, the policy is ignoring goals.
2. **Instruction shuffle:** swap order/size words. Performance should collapse or select the wrong object; if not, language is ignored.
3. **Wrist ablation / side-view ablation:** identify which views carry alignment information.
4. **Resolution ablation:** 96×54 vs 192×108 vs model-native input.
5. **Chunk ablation:** execute 2/4/8/16 actions per inference in free space and contact.
6. **Recovery ablation:** train with and without DART/DAgger correction data.

### 10.5 Final confirmation suite

Before final model selection, generate a separate frozen pack with different seeds and different compositions. Ideally a team member who did not tune the model writes it. Evaluate once or twice, not continuously. This is the main defence against overfitting to our own hidden-task predictions.

---

## 11. Ranked recommendations

Time estimates are wall-clock engineering estimates under hackathon conditions, not guarantees. “Expected gain” is qualitative because no hidden labels exist. Completion unlocks the large <15 → ≥70 scoring jump, so anything that unlocks a missing skill dominates precision tuning.

| Priority | Recommendation | Expected gain | Implementation time | Compute cost | Rationale |
|---:|---|---|---|---|---|
| 1 | **Freeze the validation protocol and extend the mock/confirmation suites** | Very high decision-quality gain | 2–4 h | Low | Prevents architecture choices based on validation loss or public-only score. Existing suite already loads. |
| 2 | **Collect broad synthetic demonstrations across the full task grammar** | Very high | 4–8 h setup plus parallel collection | Mostly CPU; parallel workers | Directly addresses absent hidden capabilities. Existing expert/training pack is a strong foundation. |
| 3 | **Fix data semantics and recording resolution** | Very high | 2–4 h | Low | Exact joint deltas, goal images, 224/native visual input, phase metadata. Bad labels invalidate every model. |
| 4 | **Add goal-image conditioning before scaling either large model** | Very high | 6–12 h for first working adapter | Moderate GPU | Goal images are the densest task specification; ignoring them is a structural handicap. |
| 5 | **Add DART/DAgger recovery rounds** | Very high | 3–6 h per round | CPU rollouts + GPU training | BC compounding error and success-only data are primary failure drivers. |
| 6 | **Train a lightweight goal-conditioned control model first** | High | 4–8 h | Low-moderate GPU | Fastest closed-loop evidence that data and goal conditioning work; fallback submission. |
| 7 | **Fine-tune π₀.₅ action expert/LoRA on the same data** | High | 8–16 h including evaluation | 1 strong GPU; substantial but feasible | Uses semantic transfer without full-model cost; compare fairly with lightweight control. |
| 8 | **Implement adaptive action chunking** | High | 3–6 h | Low | Long chunks satisfy latency in free space; short chunks preserve reactivity near contact. |
| 9 | **Train insertion/contact recovery behaviour with stall and retreat examples** | High | 6–12 h | Low-moderate | Insertion is the hardest and most repeated hidden primitive. |
| 10 | **Apply visual, instruction and scene augmentation** | Medium-high | 2–4 h | Low | Cheap robustness to broader hidden variation. Must preserve geometric semantics. |
| 11 | **Annotate and selectively use the real dataset** | Medium | 4–8 h | Low-moderate | Real appearance/grasp priors are useful, but action/goal/coverage mismatch prevents direct reliance. |
| 12 | **Probe FLUX 3 Action latency/memory exactly** | Medium but uncertain | 2–4 h probe | High GPU memory | A cheap gate; do not train before it passes. |
| 13 | **Fine-tune FLUX 3 Action only if π₀.₅ plateaus and the probe passes** | Uncertain/high | 1–3 days | High | Potentially strong world-action prior, but adaptation risk is too high as first path. |
| 14 | **Photorealistic Isaac/path-traced rendering** | Low for sim score, medium for real final | 1–2 days | High | Useful after leaderboard position is secure; hidden sim evaluation uses the same MuJoCo renderer. |
| 15 | **Video-model MPC or open-loop video rollout planning** | Low under deadline | Days | Very high | Inference cost conflicts with the `/act` budget and precision control needs. |

---

## 12. Actionable implementation plan

### Phase 0 — immediately, 0–2 hours

1. Freeze metric definitions: completions first, official points second, precision/speed third, latency as a hard gate.
2. Extend the existing mock suite with the additional tasks in §10.2.
3. Reserve a final confirmation suite and seeds; document them as untouchable during tuning.
4. Run the current baseline only as a regression reference, not as a serious hidden-task estimate.
5. In parallel, run π₀.₅ and FLUX load/inference timing probes on the exact input shape.

### Phase 1 — data foundation, 2–8 hours

1. Upgrade the recorder to exact v3 joint-delta labels, goal triplets, high-resolution observations, phase labels and privileged auxiliary targets.
2. Generate the first broad training collection with the existing expert and training pack.
3. Measure expert completion by skill family. If the expert cannot complete a skill, fix the expert before training a policy on it.
4. Add DART noise and record recovery behaviour.
5. Validate data visually: sample contact sequences, goal/current alignment, action magnitudes and chunk padding.

### Phase 2 — first closed-loop learning signal, 8–14 hours

1. Train the lightweight goal-conditioned control model.
2. Evaluate on development mocks and public regression tasks.
3. Run goal-shuffle/instruction-shuffle diagnostics immediately; do not proceed if the model ignores task inputs.
4. Train π₀.₅ action expert or LoRA on identical data and compare under identical seeds, action chunks and time budget.
5. Choose the execution-prefix strategy empirically: 2/4/8/16 actions in free space and contact phases.

### Phase 3 — recovery and scaling, 14–20 hours

1. Perform one DAgger round: roll out the best policy, label failure states with the privileged expert, retrain.
2. Scale data only in skill families where validation shows missing coverage.
3. Add contact stall/retreat training and test insertion-specific recovery.
4. If π₀.₅ is inferior or too slow, keep the lightweight model as fallback.
5. If π₀.₅ is strong and time remains, run the gated FLUX probe; only then consider a small FLUX fine-tune.

### Phase 4 — selection and submission, final 2–3 hours before cutoff

1. Evaluate the top two checkpoints on the frozen confirmation suite.
2. Select by completion count, then official points, then latency/safety margin.
3. Package every required weight/config/tokenizer file in the public ungated Hugging Face repository and verify licence redistribution.
4. Run the official self-test and at least one judged-image smoke test from a clean mount.
5. Submit early enough to preserve the one-hour cadence for a fallback correction.

---

## 13. What not to do

- Do not train only on the two public tasks and expect hidden transfer.
- Do not treat the six mock tasks as the hidden task list.
- Do not tune repeatedly on the final confirmation suite.
- Do not use leaderboard submissions to reverse-engineer hidden tasks.
- Do not use validation MSE as a model-selection metric. Robomimic's study explicitly warns that train objective and evaluation objective diverge in offline imitation [robomimic study](https://robomimic.github.io/study/).
- Do not mix real absolute-position action targets with simulator joint-delta targets without conversion and normalization separation.
- Do not apply strong flips/crops/colour transforms that destroy spatial or semantic meaning.
- Do not spend the critical path on photorealistic rendering before task coverage and recovery are fixed.
- Do not assume a larger VLA is better. Open X-Embodiment/RT-X shows positive transfer from diverse data [Open X-Embodiment](https://arxiv.org/abs/2310.08864), but the transfer does not remove the need for embodiment-specific high-precision data.

---

## 14. Key uncertainties

1. **Exact hidden compositions:** the engine schema is public evidence, not a task list.
2. **Hidden scene variation:** rules warn some judged scenes exceed public ranges but do not quantify the expansion.
3. **Real dataset quality:** curation is provisional, hand-guiding review is pending, and success labels are sampled visual judgments.
4. **π₀.₅ latency on the final Blackwell machine:** A10 measurements are only a lower-quality proxy.
5. **FLUX licensing and runtime:** public finite-action proof is not enough; both legal redistribution and inference cost remain unresolved.
6. **Expert ceiling:** if the privileged expert cannot perform bolt-through-washer reliably, synthetic coverage may require better motion planning rather than more data.
7. **Policy use of goal images:** adding channels is not enough; the model must demonstrably fail goal-shuffle controls.

---

## 15. References

### Contest and data sources

- [Reality Check rules](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/contestants/RULES.md), commit `8eda78f`.
- [Policy API](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/docs/api.md), commit `8eda78f`.
- [Tabletop task schema and scoring geometry](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/engine/rc_engine/tasks/tabletop.py), commit `8eda78f`.
- [Episode scoring](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/engine/rc_engine/score.py), commit `8eda78f`.
- [Fixture specification](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/engine/rc_engine/assets/fixture/fixture_v3.json), commit `8eda78f`.
- [Fastener conversion notes](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/engine/rc_engine/assets/fasteners/VENDORED.md), commit `8eda78f`.
- [Known image/model issues](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/contestants/KNOWN-ISSUES.md), commit `8eda78f`.
- [Official Reality Check dataset](https://huggingface.co/datasets/w3joe/reality-check-dataset), revision `v3.0`.
- [Project Sim / Kaedim SimReady Hardware](https://huggingface.co/datasets/projectsim/simready-hardware), revision `827f45cdffe63ae699351fdba58c50de73e4d40a`, CC-BY-4.0.
- [Team research branch note](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/blob/ed5f297d270ede4e3b84a596043fb8c1c0b9530f/docs/research.md), commit `ed5f297` (team repository; access-dependent).
- [Team mock validation suite](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/blob/ed5f297d270ede4e3b84a596043fb8c1c0b9530f/infra/mock_tasks/suite.json), commit `ed5f297` (team repository; access-dependent).
- [Team training-only task generator](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/blob/ed5f297d270ede4e3b84a596043fb8c1c0b9530f/infra/training_pack.py), commit `ed5f297` (team repository; access-dependent).

### Research literature and model documentation

- Black et al., [π₀.₅: a Vision-Language-Action Model with Open-World Generalization](https://arxiv.org/abs/2504.16054), 2025.
- Black Forest Labs, [FLUX 3 Action documentation](https://docs.bfl.ai/flux_3/flux3_action_overview) and [flux-action repository](https://github.com/black-forest-labs/flux-action), 2026.
- Mandlekar et al., [MimicGen: A Data Generation System for Scalable Robot Learning using Human Demonstrations](https://arxiv.org/abs/2310.17596), CoRL 2023.
- Nasiriany et al., [RoboCasa: Large-Scale Simulation of Everyday Tasks for Generalist Robots](https://robocasa.ai/), RSS 2024.
- Open X-Embodiment Collaboration, [Open X-Embodiment: Robotic Learning Datasets and RT-X Models](https://arxiv.org/abs/2310.08864), 2023/2024.
- Team et al., [Octo: An Open-Source Generalist Robot Policy](https://arxiv.org/abs/2405.12213), RSS 2024.
- Jiang et al., [VIMA: General Robot Manipulation with Multimodal Prompts](https://arxiv.org/abs/2210.03094), ICML 2023.
- Zeng et al., [Transporter Networks: Rearranging the Visual World for Robotic Manipulation](https://arxiv.org/abs/2010.14406), CoRL 2020.
- Tang et al., [IndustReal: Transferring Contact-Rich Assembly Tasks from Simulation to Reality](https://arxiv.org/abs/2305.17110), RSS 2023.
- Chi et al., [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137), 2023/2024.
- Ross et al., [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning / DAgger](https://proceedings.mlr.press/v15/ross11a.html), AISTATS 2011.
- Laskey et al., [DART: Noise Injection for Robust Imitation Learning](https://arxiv.org/abs/1703.09327), CoRL 2017.
- Ebert et al., [Visual Foresight: Model-Based Deep Reinforcement Learning for Vision-Based Robotic Control](https://arxiv.org/abs/1812.00568), 2018.
- Mandlekar et al., [What Matters in Learning from Offline Human Demonstrations for Robot Manipulation](https://robomimic.github.io/study/), CoRL 2021.
- Kim et al., [OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246), 2024.
- Kim et al., [Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success](https://arxiv.org/abs/2502.19645), 2025.
- Zhao et al., [Sim-to-Real Transfer in Deep Reinforcement Learning for Robotics: a Survey](https://arxiv.org/abs/2009.13303), 2020/2021.
