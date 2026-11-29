# Team Zero-Shot · Reality Check

A UR12e has a bolt, a nut and two destinations. “The nut must wait for the bolt” and “the bolt must wait for the nut” describe the same finished bench, but require different actions. **Guarded v22.3**, the default on `main`, uses cameras to find the parts, language to order the placements, and scripted skills to move the arm.

**[Run the policy](docs/GUIDE.md#run-the-policy) · [Watch both demonstrations](docs/GUIDE.md#watch-the-order-change) · [Build on it](docs/GUIDE.md#build-on-it) · [See the evidence](docs/GUIDE.md#what-the-tests-establish)**

| Bolt first | Nut first |
|---|---|
| [![Bolt-first simulation preview](docs/demos/bolt-first.gif)](docs/demos/bolt-first.mp4?raw=true) | [![Nut-first simulation preview](docs/demos/nut-first.gif)](docs/demos/nut-first.mp4?raw=true) |
| [Full MP4](docs/demos/bolt-first.mp4?raw=true) · [Run record](docs/demos/bolt-first.json) | [Full MP4](docs/demos/nut-first.mp4?raw=true) · [Run record](docs/demos/nut-first.json) |

Both clips use the same initial physics state. The previews are accelerated; the full videos show camera observations at simulation time. These are **team-authored simulations**, not hidden tasks or real-arm footage.

## Start here

| If you want to… | Open |
|---|---|
| Run the released policy offline | [Weights, Docker and self-test](docs/GUIDE.md#run-the-policy). The release adapter is separate from Git; the perception snapshot alone is not enough. |
| Understand a decision | [Walk through one instruction](docs/GUIDE.md#from-instruction-to-motion), then read [clause repair](policy/repair.py) and the [order gate](policy/precedence.py). |
| Change motion or perception | [Assembly controller](policy/assembly.py), [motion skills](policy/skills.py), [inventory models](policy/perc_net.py). |
| Extend or retrain the order model | [Training recipe](docs/GUIDE.md#train-a-new-order-adapter), [data generator](training/order/data.py), [tests](tests/). |
| Recreate the videos | [Replay commands](docs/GUIDE.md#record-a-replay), [task definitions](docs/demos/packs/order.json), [recorder](tools/record_demo.py). |
| Explore the original starter | [Server and VLA examples](examples/), [BC training](tools/train_bc.py), [scripted expert](tools/expert.py), [SDK](rc_sdk/). These are not the default policy. |

On the final **32 matched proxy starts**, the guarded policy completed **28** under judge settings versus **20** for pure v22.3; with force stops enforced, it completed **23** versus **16**. It still triggered six strict stops. [Full comparison and limitations](docs/GUIDE.md#what-the-tests-establish).

`main` is the contributor release. The [tested policy source](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/commit/8c37e3701435ebea01f9c42fc2b65ffffc8e4410) and [pure v22.3](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/commit/ab7b0306e385c6bed990dbf2ae44159b96706557) are pinned separately. Publishing here is not a competition submission.
