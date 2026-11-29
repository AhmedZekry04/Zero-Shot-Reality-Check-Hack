# Guarded v22.3: run it, understand it, extend it

This is a **camera-driven assembly controller with a learned order decision**, not an end-to-end action model. The learned layer can reverse two already-bound operations. It cannot invent a step, bind a part to a different seat, or produce a joint command. The controller, perception weights and motion limits are the same as the tested [guarded policy](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/commit/8c37e3701435ebea01f9c42fc2b65ffffc8e4410).

## Watch the order change

Two actual rollouts, not expert demonstrations. Both start with an M24 bolt and an M36 nut in the same poses, with the same bore and pocket. Watch which part the gripper carries first. The instruction and goal order change; the grasp and insertion code do not.

| Instruction suffix | Watch | Inspect |
|---|---|---|
| **“The nut must wait for the bolt.”** Bolt → bore, then nut → pocket. | [![Accelerated bolt-first preview](demos/bolt-first.gif)](demos/bolt-first.mp4?raw=true) | [Full MP4](demos/bolt-first.mp4?raw=true) · [episode metadata](demos/bolt-first.json) |
| **“The bolt must wait for the nut.”** Nut → pocket, then bolt → bore. | [![Accelerated nut-first preview](demos/nut-first.gif)](demos/nut-first.mp4?raw=true) | [Full MP4](demos/nut-first.mp4?raw=true) · [episode metadata](demos/nut-first.json) |

These are replays of two selected proxy cases, not a random sample or the original scored runs. Both use seed `33272` with force stops enforced. Each MP4 shows the left and wrist observations side by side. The recorder holds the last observation while an action chunk executes and holds the terminal frame for 1.5 seconds. The right camera still reaches the policy.

## Run the policy

**What you need:** Docker, the pinned Linux/amd64 policy image, and an external weights directory. A GPU speeds up rollouts; the self-test works on CPU. The simulator is not needed for the self-test. Run commands from the repository root unless stated otherwise.

### 1. Assemble the offline snapshot

| Component | Revision or source | Destination under `WEIGHTS` |
|---|---|---|
| [Release perception](https://huggingface.co/Dyst0/zero-shot-rc-perception/tree/4c3ec10da45221edd914dddee27243423cf53e50) | `4c3ec10da45221edd914dddee27243423cf53e50` | Root; retain calibration, pose, `perc/`, `perc_held/`, `perc_held2/` |
| [Google FLAN-T5-small](https://huggingface.co/google/flan-t5-small/tree/0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab) | `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab` | `language/base/` |
| Team's rank-16 order adapter | `warm_ff`, round 2, checkpoint 360 | `order/adapter/{adapter_config.json,adapter_model.safetensors}` |

**Availability:** The first two components are public. The released adapter is distributed by the maintainers in `v22.3-guarded-order-kit.zip`; there is no public combined snapshot linked here. Obtain the kit to reproduce the released policy. Without it you can [train your own adapter](#train-a-new-order-adapter) or run [pure v22.3](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/tree/ab7b0306e385c6bed990dbf2ae44159b96706557) with just the perception snapshot. Missing weights are **not** a classifier abstention.

On a connected machine with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli), GNU `sha256sum` and `unzip`:

```sh
CODE="$PWD"
export WEIGHTS="$HOME/rc-weights/guarded-v223"
KIT="$HOME/Downloads/v22.3-guarded-order-kit.zip"   # adjust to the actual download
mkdir -p "$WEIGHTS/language/base" "$WEIGHTS/order/adapter"
hf download Dyst0/zero-shot-rc-perception --revision 4c3ec10da45221edd914dddee27243423cf53e50 \
  --local-dir "$WEIGHTS"
hf download google/flan-t5-small --revision 0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab \
  config.json generation_config.json model.safetensors special_tokens_map.json spiece.model \
  tokenizer.json tokenizer_config.json --local-dir "$WEIGHTS/language/base"
unzip -j "$KIT" 'weights-overlay/order/adapter/*' -d "$WEIGHTS/order/adapter"
(cd "$WEIGHTS" && sha256sum -c "$CODE/docs/weights.sha256")
```

Require **all** hashes to match [the release manifest](weights.sha256). Keep the snapshot outside Git. The runtime makes no network requests. For a competition submission, the rules require **one** eligible, public model snapshot containing everything; three local sources are not a submission URL. Preserve model licences and attribution if redistributing.

### 2. Check the actual class and contract

```sh
export IMAGE=ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4
docker pull --platform linux/amd64 "$IMAGE"
docker run --rm --platform linux/amd64 --network none --read-only \
  --tmpfs /scratch:rw,mode=1777 -e HOME=/scratch -e TMPDIR=/scratch -e HF_HUB_OFFLINE=1 \
  -v "$PWD:/submission:ro" -v "$WEIGHTS:/weights:ro" -w /submission \
  --entrypoint python "$IMAGE" scripts/selftest.py --weights /weights
```

Require `ALL PASS`, not `CONTRACT ONLY`. The [manifest](../manifest.json) selects `policy.precedence:Guarded`, schema 3. The self-test checks loading, one action, and the HTTP contract. It does **not** establish that an assembly task completes. For the public tasks, follow the [organizers’ practice guide](https://github.com/lucasucal/reality-check-contestants/blob/main/contestants/PRACTICE.md), passing this checkout as `--repo` and the assembled directory as `--weights-dir`.

## From instruction to motion

1. **Locate the scene.** At HOME the policy calibrates the side cameras and estimates fixture pose. Wrist surveys and learned perception build the visible inventory. Start with [scene perception](../policy/scene_perception.py), [fixture fitting](../policy/fixture_pose.py), and [wrist inventory](../policy/topdown.py).
2. **Bind part and seat.** The [parser](../policy/instruction_parser.py) creates `PlanStep` objects. [Repair](../policy/repair.py) leaves complete pairs and pose/support plans untouched. It may recover missing clauses or a clear tray exclusion only if the visible parts bind uniquely, the seats exist, and reparsing yields exactly the intended part–seat pairs.
3. **Choose the earlier operation.** The [scheduler](../policy/assembly.py) supplies the baseline order. The [guard](../policy/precedence.py) considers only two distinct supported placement kinds without pose or support constraints. Recognized explicit priority cues are deterministic. Otherwise, it scores “A first”, “B first” and “no prescribed order” twice, with the part labels swapped. After mapping labels back, both predictions must agree at ≥0.90 confidence. An ineligible, uncertain or neutral result preserves the **scheduled** order, which need not equal the parser’s clause order.
4. **Move the arm.** [Assembly](../policy/assembly.py) executes the selected steps using the [shared motion skills](../policy/skills.py). Action chunks remain bounded and go through the existing motion limiter. The policy receives camera views, goal images, the instruction and proprioception, not the simulator’s object poses or success flag.

For the nut-first clip, both clauses still mention the bolt before the nut. Reversing **only** the two existing placements satisfies “the bolt must wait for the nut”. By contrast, “put the washer **onto** the bolt” expresses a support relation: do not treat it as two independent placements or let this classifier reorder it.

## What the tests establish

Held-back reversal suite: four opposite-order tasks and four controls, each at four seeds. Each arm saw identical initial-state hashes. The `measure` engine records force crossings; `enforce` terminates on a protective stop. An episode that completes in `measure` may still exceed a limit.

| Policy | Correct schedule /32 | Judge completions /32 | Judge mean points | Strict completions /32 | Strict mean points | Strict stops |
|---|---:|---:|---:|---:|---:|---:|
| Pure v22.3 | 23 | 20 | 60.20 | 16 | 46.93 | 8 |
| Clause repair | 23 | 20 | 60.13 | 16 | 46.88 | 8 |
| Repair + fixed scheduler | 23 | 22 | 65.25 | 17 | 49.58 | 8 |
| **Repair + guarded adapter** | **31** | **28** | **79.44** | **23** | **64.55** | **6** |

The guarded policy got both directions right in **8/8** matched reversal scenes; none of the other arms got both right in any scene. It still failed nine strict episodes: six stops and three step limits. Its highest measured force in judge mode was **405.9 N**. Fewer stops do not constitute real-arm safety clearance.

The [machine-readable report](results/order-results.json) separates judge/strict modes, checkpoint iterations, task-level results, paired rescues/regressions, latency and force. For the table above, inspect `judge.final_guarded` and `strict.final_guarded`. Across the three final guarded comparison suites, guarded completed 81/100 versus repair’s 60/100 in judge mode; strict was 68/100 versus 51/100. These language-heavy tests do not establish a hidden-task score or superiority over v22.5/v22.6.

## Record a replay

Use the [Pack-2 public simulator](https://github.com/lucasucal/reality-check-contestants) and a verified weights directory. For the recorded clips, the participant bundle’s `PUBLISHED_FROM` was `60b22acaa2deda6b93b18d8af04e178f62a7c561`, and the `rc_engine` source/assets tree hash was `bfeef89401fda4e71255c93f2afa7acec1d09555916222b29a932cd1c7744d66`. A newer simulator or different renderer may give different outcomes.

```sh
export BUNDLE=/absolute/path/to/reality-check-practice   # contains engine/rc_engine/
OUT="$HOME/rc-replays/guarded-v223"
mkdir -p "$OUT"
for spec in 'pf_fasteners_0 bolt-first' 'pf_fasteners_1 nut-first'; do
  set -- $spec
  docker run --rm --platform linux/amd64 --network none --read-only \
    --user "$(id -u):$(id -g)" --tmpfs /scratch:rw,mode=1777 \
    -e HOME=/scratch -e TMPDIR=/scratch -e MUJOCO_GL=egl -e RC_SAFETY_STOP=enforce \
    -e RC_RENDER_OFFSAMPLES=0 -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 -e LP_NUM_THREADS=2 \
    -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/submission:/engine \
    -v "$PWD:/submission:ro" -v "$BUNDLE/engine:/engine:ro" -v "$WEIGHTS:/weights:ro" \
    -v "$OUT:/out" -w /submission --entrypoint python "$IMAGE" \
    tools/record_demo.py "$1" "/out/$2.mp4" --seed 33272
done
```

Use a new output directory for each run. The [recorder](../tools/record_demo.py) calls the manifest policy with normal observations; only the recorder reads the initial state hash, score and safety measurements. Compare the two output JSONs: the hashes should match, the instructions should differ, and `end` tells you whether each run actually completed. Do not silently drop a stopped replay.

## Train a new order adapter

This classifier did **not** learn joint actions from every demo frame. The [text corpus](../training/order/demo_texts.json) supplies task vocabulary. The [generator](../training/order/data.py) constructs counterfactual pairs: the same parts and destinations, but opposite priority or no required order. Both label assignments train together so “A” cannot simply mean “first noun mentioned”.

The [single-GPU training recipe](../training/order/train.py) uses the release image, a CUDA GPU with bfloat16 support, the pinned base and a **new** output directory. It needs neither simulator access nor the released adapter:

```sh
mkdir -p "$HOME/rc-training"
docker run --rm --platform linux/amd64 --gpus all --network none \
  --user "$(id -u):$(id -g)" --tmpfs /scratch:rw,mode=1777 \
  -e HOME=/scratch -e TMPDIR=/scratch -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
  -v "$PWD:/submission:ro" -v "$WEIGHTS/language/base:/base:ro" \
  -v "$HOME/rc-training:/out" -w /submission --entrypoint python "$IMAGE" \
  -m training.order.train --base /base --output /out/run-01
```

Round 1 trains rank-16 LoRA on `q`, `v`, `wi_0`, `wi_1`, `wo` using 5,406 examples. Round 2 warm-starts the adapter, adds hard contrasts (39,666 mixed rows), and keeps original examples in every batch. The objective combines swapped-label cross-entropy with a probability-consistency penalty. Checkpoints are compared every 60 steps, penalizing confident errors. The released winner got 711/711 labels right on the selection set, covering 663 at the guard threshold. That is **checkpoint selection**, not independent policy evidence.

The candidate files land in `run-01/warm_ff/`. Test them in a separate weights directory; do not overwrite the release or assume a byte-identical checkpoint on different hardware. For a change to training data, split by whole wording and composition families, not frames or shuffled paraphrases.

## Build on it

| If the first error is… | Change first | Smallest useful check |
|---|---|---|
| Missing clause or wrong exclusion | [Bounded repair](../policy/repair.py) | Keep complete, ambiguous, pose and support instructions unchanged. |
| Correct parts and seats, wrong order | [Order model and gate](../policy/precedence.py) | Flip only the required order on the same initial state. Test neutral wording and abstention too. |
| Correct plan, failed grasp or placement | [Perception](../policy/scene_perception.py) or [motion skill](../policy/skills.py) | Inspect before/after wrist views; count false retries and force stops. More language training cannot fix contact. |

Start a feature branch, add a minimal regression test under [tests](../tests/), and run:

```sh
docker run --rm --platform linux/amd64 --network none -v "$PWD:/submission:ro" \
  -w /submission --entrypoint python "$IMAGE" -m unittest discover -s tests -v
```

Before proposing a new default, compare the unchanged release, a deterministic alternative, and the candidate on fresh matched scenes. Report successes **lost** as well as rescued, points, protective stops, force peaks, latency and duration. Retain the 1,200-step/90-second budgets and the offline schema-3 contract. Keep truth-based checks in evaluation tooling. A simulation improvement is not authorization to run on hardware.

**Credits:** [Reality Check contestant pack and rules](https://github.com/lucasucal/reality-check-contestants), [SimReady Hardware assets](https://huggingface.co/datasets/projectsim/simready-hardware) (Project Sim, CC BY 4.0; shown in rendered frames), [release perception models](https://huggingface.co/Dyst0/zero-shot-rc-perception), and [FLAN-T5-small](https://huggingface.co/google/flan-t5-small). The [earlier wrist-detector experiment](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/pull/14) is historical, not part of this release.
