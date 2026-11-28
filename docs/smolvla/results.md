# SmolVLA — Team Zero-Shot

## Baseline protocol

- Branch: `devin/1795877809-smolvla` (PR base: `dev`).
- Reference: authoritative contestant pack `a4979fcf6edbb147c6e76ac9f7c1f22112e00589` (v13), and team harness commit `46885d9`. The reference worktree is read-only input; neither privileged code nor benchmark fixtures are part of the submission policy.
- Training source: pinned synthetic expert, disjoint `train_*` tasks, seeds 25000+. Disable expert noise so actions are the exact requested command, not shifted measured positions. Store live and goal camera triplets in wrist/left/right order. The Phase 1 real-robot dataset is not used.
- Model: pretrained `lerobot/smolvla_base@5e8d12a`, UR12e 7-D features, new state/action normalization, 16-step training horizon, eight-step execution prefix, frozen vision/expert-only BF16 fine-tuning. Goal pixels are retained but not used by this baseline.
- Images are stored at 224×224 and resized to 256×256 before the vision encoder so its 16×16 patch grid is divisible by the connector's pixel-shuffle factor of four.
- Evaluation: public tasks and six mock tasks, seeds 9000–9003, official engine v2 points, 1,200 steps and 90 s act-request budget. Estimate = 25% public mean + 75% mock mean; this is **not** an actual hidden leaderboard score. Shorter evaluations are plumbing checks.

## Runs

| Run | Training | Full public score | Full mock score | Weighted mock proxy | Status |
|---|---|---:|---:|---:|---|
| Base example | Unadapted; six outputs, closed gripper | — | — | — | Attached-pack diagnostic: protective stop on step 1 |
| UR12e smoke | 200 updates; up to 8 demonstration episodes | — | — | — | Pending |
| UR12e baseline | Full successful synthetic demo set | — | — | — | Pending |

Old-engine demonstrations, including `v13-synthetic-r2/demos`, are excluded: the home pose, tool and wrist camera orientation, spawn region, and safety model changed. The baseline collects new exact-command samples on the dedicated `smolvla-ur12e-data-1795877809` volume and checks source and conversion receipts for the attached pack revision.

The smoke collection yielded **12 successful episodes / 5,544 frames**; the smoke conversion retained **8 episodes / 3,776 frames**. The 25000–25003 baseline collection yielded **43 successful episodes / 19,358 frames**. The first GPU smoke reached the vision connector but failed before an optimizer update: the 224-pixel input produced a 14×14 patch grid incompatible with its pixel shuffle. The retry increases only the model input size; the same dataset is reused.

### Attached-pack unadapted diagnostic

`bolt_to_tray`, seed 9000, capped at 120 steps: **0.00 official points**, no completion, precision 0, `protective_stop` on step 1, no protocol failure. The only measured /act call took **311.4 ms** (not a stable latency estimate). NVIDIA A10G sandbox peak, including the engine, was **1,672 MiB**. [Modal run](https://modal.com/apps/zeroshot/main/ap-nzZxVa241ALL0wxpP1ybQZ). This is one diagnostic repetition, not a full public score.

### Pre-attachment unadapted diagnostic

`bolt_to_tray`, seed 9000, capped at 120 steps (6 s simulated): **0.00 points**, no completion, precision 0, no protocol failure. On NVIDIA A10, /act mean/p50/p95 were **22.4 / 16.4 / 18.4 ms**, and sandbox peak VRAM (including engine) was **1,646 MiB**. The runner reported 106 elbow-limit clamps and shoulder/wrist clamps. This used the superseded engine and is not comparable to attached-pack runs. The example's weights and processors were pointed at local VLM assets without changing its action translation or state. [Modal run](https://modal.com/apps/zeroshot/main/ap-VHijtK2Dy83qml8Qe8M3Mu).

### Attached-pack compliance

- **Engine and scoring:** the attachment was extracted and verified. Local Docker image `rc-engine:a4979fc`; Modal loads the attached engine, runner, and checks into the pinned v13 runtime. Scoring uses the official implementation.
- **Action/API:** schema 3; six commanded joint deltas plus absolute gripper, at most 16 actions. The adapter tracks applied commands from the new HOME, constrains J1/J3 and joint origins, and limits estimated flange travel to 14 mm per control step. This is a commanded-motion envelope, not a guarantee against physical stops.
- **Training/eval isolation:** training uses the disjoint `train_*` pack; the six mock tasks loaded and reset in the attached engine at all four held-out seeds, with no initial arm safety violations. A headless expert check at seed 25000 completed one multi-nut, one standing-bolt, and one washer-over-hole episode without protective stops; one insert-decoy task timed out with partial credit and no stop.
- **Packaging and runtime:** offline checkpoint and local VLM/tokenizer paths; no privileged data at inference. The attached starter's `ALL PASS` self-test, full closed-loop score, and judged-hardware performance remain release gates.

## Reproduce

Create a separate worktree on the SmolVLA branch and a detached reference worktree at `46885d9`. Set `RC_BUNDLE` to the extracted pack at `a4979fc`, and `RC_REFERENCE` to the reference worktree. Provision the team's Modal credentials through the environment. In the SmolVLA worktree:

```sh
docker build -t rc-engine:a4979fc "$RC_BUNDLE/engine"
modal run -d smolvla/modal_run.py::prepare --smoke --output /path/to/smoke.json
modal run -d smolvla/modal_run.py::initial --output /path/to/initial.json
modal run -d smolvla/modal_run.py::prepare --tag a4979fc-baseline-data-r1 \
  --first 25000 --last 25003 --shard-size 2
modal run -d smolvla/modal_run.py::experiment --data-tag a4979fc-baseline-data-r1 --tag a4979fc-baseline-r1 \
  --steps 15000 --max-seconds 5400 --episode-limit 0 \
  --seeds 9000-9003 --max-steps 0 --tasks '' --output /path/to/baseline.json
```

Model weights and training metadata are kept on `smolvla-ur12e-models-1795877809`. GPU-only cost estimates use the advertised Modal rate and do not include CPU, RAM, idle container time or storage. Do not publish or submit without team approval.
