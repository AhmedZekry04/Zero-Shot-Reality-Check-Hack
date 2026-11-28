# SmolVLA — Team Zero-Shot

## Baseline protocol

- Branch: `devin/1795877809-smolvla` (PR base: `dev`).
- Reference: authoritative contestant pack `a4979fcf6edbb147c6e76ac9f7c1f22112e00589` (v13), and team harness commit `46885d9`. The reference worktree is read-only input; neither privileged code nor benchmark fixtures are part of the submission policy.
- Training source: all **90 real episodes / 22,410 frames** in `w3joe/reality-check-dataset` LeRobot v3.0 at `39a058fa0a71ab0ae60dbdc14a83bab9e4964551`, 20 Hz. The local copy, current `v3.0` tag, and `main` resolve to this revision; the pack describes a 93-episode MIT dataset, but this downloadable v3.0 has 90 episodes and no Hub license field. No synthetic or benchmark episodes enter this baseline.
- Arm labels are **achieved-motion proxies**, not recorded commands: subtract consecutive same-episode measured joint positions, clip to ±0.05 rad, and preserve the recorded gripper target. The audit found zero difference between the source arm labels and the next measured positions on nonterminal rows, **310 clipped frames / 314 clipped joint values**, max raw delta **0.08118 rad**, and **90 terminal zero-delta holds**.
- Model: pretrained `lerobot/smolvla_base@5e8d12a`, 7-D features, fresh state/action statistics, 16-step horizon and eight-step execution prefix. BF16, frozen vision/expert-only, seed 2026, batch 8, LR 1e-4, up to 3,500 updates or 90 minutes on A100. The original 640×360 wrist/left/right videos and task strings are preserved; the model pads/resizes to 256×256. No goals are available in the real dataset or used in this baseline.
- Evaluation: public tasks and six mock tasks, seeds 9000–9003, official engine v2 points, 1,200 steps and 90 s act-request budget. Estimate = 25% public mean + 75% mock mean; this is **not** an actual hidden leaderboard score. Shorter evaluations are plumbing checks.

## Runs

| Run | Training | Full public score | Full mock score | Weighted mock proxy | Status |
|---|---|---:|---:|---:|---|
| Base example | Unadapted; six outputs, closed gripper | — | — | — | Attached-pack diagnostic: protective stop on step 1 |
| Synthetic plumbing smoke | 200 updates on 8 episodes | — | — | — | Attached starter `ALL PASS`; not the comparison baseline |
| Real-data UR12e baseline | All 90 episodes, achieved-motion proxies | — | — | — | Training on A100 |

The earlier synthetic collection provided 12 successful episodes / 5,544 frames for a smoke and a separate 43-episode / 19,358-frame set. Neither is used in the real baseline. Follow-up collection and broader synthetic conversion were stopped when the team switched strategy; no hyperparameter sweep was launched. The first GPU smoke failed on the vision connector because its 224-pixel input gave a 14×14 patch grid incompatible with a shuffle factor of four. Changing only the model input to 256 resolved that failure on the explicit A100 retry: 200 updates in 68.37 s end to end, 2,217.8 MiB peak PyTorch GPU allocation, estimated $0.0399 GPU-only. It reached the attached starter's `ALL PASS` and ran 120 steps on `bolt_to_tray` seed 9000 without a protective stop: 0.0 points, 252.9/255.4/268.9 ms mean/p50/p95, 1,977 MiB sandbox VRAM peak on A10. [Synthetic smoke](https://modal.com/apps/zeroshot/main/ap-F94X8JddhjnmADiGEfLvO7).

### Attached-pack unadapted diagnostic

`bolt_to_tray`, seed 9000, capped at 120 steps: **0.00 official points**, no completion, precision 0, `protective_stop` on step 1, no protocol failure. The only measured /act call took **311.4 ms** (not a stable latency estimate). NVIDIA A10G sandbox peak, including the engine, was **1,672 MiB**. [Modal run](https://modal.com/apps/zeroshot/main/ap-nzZxVa241ALL0wxpP1ybQZ). This is one diagnostic repetition, not a full public score.

### Pre-attachment unadapted diagnostic

`bolt_to_tray`, seed 9000, capped at 120 steps (6 s simulated): **0.00 points**, no completion, precision 0, no protocol failure. On NVIDIA A10, /act mean/p50/p95 were **22.4 / 16.4 / 18.4 ms**, and sandbox peak VRAM (including engine) was **1,646 MiB**. The runner reported 106 elbow-limit clamps and shoulder/wrist clamps. This used the superseded engine and is not comparable to attached-pack runs. The example's weights and processors were pointed at local VLM assets without changing its action translation or state. [Modal run](https://modal.com/apps/zeroshot/main/ap-VHijtK2Dy83qml8Qe8M3Mu).

### Attached-pack compliance

- **Engine and scoring:** the attachment was extracted and verified. Local Docker image `rc-engine:a4979fc`; Modal loads the attached engine, runner, and checks into the pinned v13 runtime. Scoring uses the official implementation.
- **Action/API:** schema 3; six commanded joint deltas plus absolute gripper, at most 16 actions. The adapter tracks applied commands from the new HOME, constrains J1/J3 and joint origins, and limits estimated flange travel to 14 mm per control step. This is a commanded-motion envelope, not a guarantee against physical stops.
- **Training/eval isolation:** real-world training uses no simulated benchmark definitions or seeds; the six mock tasks loaded and reset in the attached engine at all four held-out seeds, with no initial arm safety violations.
- **Packaging and runtime:** offline checkpoint and local VLM/tokenizer paths; no privileged data at inference. The attached starter's `ALL PASS` self-test, full closed-loop score, and judged-hardware performance remain release gates.

## Reproduce

Create a separate worktree on the SmolVLA branch and a detached reference worktree at `46885d9`. Set `RC_BUNDLE` to the extracted pack at `a4979fc`, and `RC_REFERENCE` to the reference worktree. Provision the team's Modal credentials through the environment. In the SmolVLA worktree:

```sh
docker build -t rc-engine:a4979fc "$RC_BUNDLE/engine"
modal run -d smolvla/modal_run.py::initial --output /path/to/initial.json
SMOLVLA_TRAIN_GPU=A100 modal run -d smolvla/modal_run.py::real_baseline --output /path/to/baseline.json
```

Model weights and training metadata are kept on `smolvla-ur12e-models-1795877809`. The run logs estimated training compute (GPU, requested CPU and RAM) separately from GPU-only cost; neither includes startup/idle, storage, data conversion, or evaluation, and neither is an invoice total. Do not publish or submit without team approval.
