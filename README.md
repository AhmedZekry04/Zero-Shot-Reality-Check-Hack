# Team Zero-Shot · Reality Check

A UR12e has a bolt, a nut and two destinations. “The nut must wait for the bolt” and “the bolt must wait for the nut” describe the same finished bench, but require different actions. **Guarded v22.3**, the default on `main`, uses cameras to find the parts, language to order the placements, and scripted skills to move the arm.

**[Method](#why-learn-the-order) · [Task performance](#task-performance) · [Run the policy](docs/GUIDE.md#run-the-policy) · [Build on it](docs/GUIDE.md#build-on-it)**

| Bolt first | Nut first |
|---|---|
| [![Bolt-first simulation preview](docs/demos/bolt-first.gif)](docs/demos/bolt-first.mp4?raw=true) | [![Nut-first simulation preview](docs/demos/nut-first.gif)](docs/demos/nut-first.mp4?raw=true) |
| [Full MP4](docs/demos/bolt-first.mp4?raw=true) · [Run record](docs/demos/bolt-first.json) | [Full MP4](docs/demos/nut-first.mp4?raw=true) · [Run record](docs/demos/nut-first.json) |

Both clips use the same initial physics state. The previews are accelerated; the full videos show camera observations at simulation time. These are **team-authored simulations**, not hidden tasks or real-arm footage.

## Why learn the order?

The task is to move the requested fasteners to the correct tray, bore or pocket, in the specified order when one is given. The goal images show *where* the parts should end up, not *which one moves first*. Pure v22.3 could identify the right bolt, nut and seats yet attempt the nut first when the instruction required the bolt first. Neither a better detector nor a more accurate grasp fixes that decision.

We kept v22.3’s perception and motion skills and trained only the decision that was wrong. A fixed ordering rule is a useful comparison: it completed all four bolt-first starts, but **none** of the four nut-first starts in the same scenes under judge settings. A useful scheduler has to respond to the instruction in both directions.

### How one instruction becomes motion

1. **Find the parts and seats.** The side and wrist cameras locate the fixture and build a visible part inventory. The [parser](policy/instruction_parser.py) binds each requested part to a destination. A [repair rule](policy/repair.py) can recover a missing clause or an explicit exclusion, but only when it can identify the part and seat unambiguously.
2. **Decide what goes first.** For two eligible placements, the [scheduler](policy/precedence.py) handles explicit cues with rules. Otherwise it gives FLAN-T5-small two readings of the instruction: first calling the bolt A and the nut B, then swapping the labels. Both readings must choose the same physical part at ≥90% model confidence. Disagreement, low confidence or “no required order” keeps v22.3’s existing schedule. Placements with a support or pose constraint bypass the classifier.
3. **Execute the existing skills.** For “the bolt must wait for the nut,” the arm seats the nut before inserting the bolt. The model only orders those operations; it cannot change their destinations or command a joint. The [motion controller](policy/assembly.py) and [motion limits](policy/skills.py) remain in charge of grasp, carry and release.

**How we trained it.** We took placement wording from demonstrations and generated examples with the *same* parts and destinations but three different labels: A first, B first, or either order. We kept the base language model frozen and trained a small set of additional weights (a rank-16 LoRA adapter) on 5,406 examples. A second round mixed the original examples with harder ones, including references to “the pocket placement” rather than the part itself (39,666 examples total in that round). Training penalized disagreement between swapped readings. We chose the release by comparing **completed simulation episodes** with the simpler alternatives, not by language accuracy alone. [Training code](training/order/train.py) · [Example generator](training/order/data.py)

## Task performance

We compared four policies on the **same 32 held-back simulation starts**: four order-reversal tasks, two other team-authored tasks and two public tasks, each at four seeds. *Judge mode* measures force-limit crossings; *strict mode* stops the episode when a limit is exceeded. A correct schedule is not necessarily a successful placement.

| Policy | Correct schedules /32 | Judge completions /32 | Judge mean points | Strict completions /32 | Strict stops |
|---|---:|---:|---:|---:|---:|
| Pure v22.3 | 23 | 20 | 60.20 | 16 | 8 |
| + clause repair | 23 | 20 | 60.13 | 16 | 8 |
| Repair + fixed scheduler | 23 | 22 | 65.25 | 17 | 8 |
| **Repair + guarded learned scheduler** | **31** | **28** | **79.44** | **23** | **6** |

**Where it helped:** all eight additional judge-mode completions over pure came from two instructions: *insert the bolt before seating the nut*, and *seat the nut before moving the washer to the tray*. Each went from 0/4 to 4/4. Completion counts were unchanged on the other six tasks, including both public controls.

<details>
<summary>Completions by task (four starts per task)</summary>

| Required operation(s), in order where specified | Pure: judge | Guarded: judge | Pure: strict | Guarded: strict |
|---|---:|---:|---:|---:|
| Insert bolt, then seat nut | 0 | 4 | 0 | 4 |
| Seat nut, then insert bolt | 2 | 2 | 3 | 3 |
| Move washer to tray, then seat nut | 4 | 4 | 1 | 1 |
| Seat nut, then move washer to tray | 0 | 4 | 0 | 3 |
| Seat smaller nut, then move larger nut to tray | 4 | 4 | 4 | 4 |
| Move the non-excluded bolt to the tray | 3 | 3 | 2 | 2 |
| Public `bolt_to_tray` | 4 | 4 | 3 | 3 |
| Public `bolt_and_nut_to_fixture` | 3 | 3 | 3 | 3 |

</details>

**What remains unsolved:** on washer-first placements, the guarded policy got the schedule right on every start but completed only one with strict stops enabled. Across the full strict suite, six episodes ended in protective stops and three hit the step limit. These tests show an ordering improvement, **not** an official hidden-task score or real-arm safety clearance. [Machine-readable results](docs/results/order-results.json) · [Evaluation details](docs/GUIDE.md#what-the-tests-establish)

## Start here

| If you want to… | Open |
|---|---|
| Run the released policy offline | [Weights, Docker and self-test](docs/GUIDE.md#run-the-policy). The release adapter is separate from Git; the perception snapshot alone is not enough. |
| Understand a decision | [Walk through one instruction](docs/GUIDE.md#from-instruction-to-motion), then read [clause repair](policy/repair.py) and the [order gate](policy/precedence.py). |
| Change motion or perception | [Assembly controller](policy/assembly.py), [motion skills](policy/skills.py), [inventory models](policy/perc_net.py). |
| Extend or retrain the order model | [Training recipe](docs/GUIDE.md#train-a-new-order-adapter), [data generator](training/order/data.py), [tests](tests/). |
| Recreate the videos | [Replay commands](docs/GUIDE.md#record-a-replay), [task definitions](docs/demos/packs/order.json), [recorder](tools/record_demo.py). |
| Explore the original starter | [Server and VLA examples](examples/), [BC training](tools/train_bc.py), [scripted expert](tools/expert.py), [SDK](rc_sdk/). These are not the default policy. |

`main` is the contributor release. The [tested policy source](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/commit/8c37e3701435ebea01f9c42fc2b65ffffc8e4410) and [pure v22.3](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/commit/ab7b0306e385c6bed990dbf2ae44159b96706557) are pinned separately. Publishing here is not a competition submission.
