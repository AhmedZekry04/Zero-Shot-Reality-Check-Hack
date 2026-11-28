# SmolVLA — Team Zero-Shot

## Baseline protocol

- Branch: `devin/1795877809-smolvla` (PR base: `dev`).
- Reference: contestant pack v13 and team harness commit `46885d9`. The reference worktree is read-only input; neither privileged code nor benchmark fixtures are part of the submission policy.
- Training source: pinned synthetic expert, disjoint `train_*` tasks, seeds 25000+. Disable expert noise so actions are the exact requested command, not shifted measured positions. Store live and goal camera triplets in wrist/left/right order. The Phase 1 real-robot dataset is not used.
- Model: pretrained `lerobot/smolvla_base@5e8d12a`, UR12e 7-D features, new state/action normalization, 16-step training horizon, eight-step execution prefix, frozen vision/expert-only BF16 fine-tuning. Goal pixels are retained but not used by this baseline.
- Evaluation: public tasks and six mock tasks, seeds 9000–9003, official engine v2 points, 1,200 steps and 90 s act-request budget. Estimate = 25% public mean + 75% mock mean; this is **not** an actual hidden leaderboard score. Shorter evaluations are plumbing checks.

## Runs

| Run | Training | Full public score | Full mock score | Weighted mock proxy | Status |
|---|---|---:|---:|---:|---|
| Base example | Unadapted; six outputs, closed gripper | — | — | — | Optional diagnostic |
| UR12e smoke | 200 updates; up to 8 demonstration episodes | — | — | — | Pending |
| UR12e baseline | Full successful synthetic demo set | — | — | — | Pending |

The designated shared `v13-synthetic-r2/demos` was empty at inspection. Other candidate data tags contained mock definitions and/or DART-time action perturbation. The baseline collects new exact-command samples on the dedicated `smolvla-ur12e-data-1795877809` volume instead.

## Reproduce

Create a separate worktree on the SmolVLA branch and a detached reference worktree at `46885d9`. Keep the official v13 contestant pack alongside them or set `RC_BUNDLE`. Set `RC_REFERENCE` to the reference worktree and provision the team's Modal credentials through the environment. In the SmolVLA worktree:

```sh
modal run -d smolvla/modal_run.py::prepare
modal run -d smolvla/modal_run.py::experiment --output /path/to/smoke.json
modal run -d smolvla/modal_run.py::experiment --tag baseline-r1 \
  --steps 15000 --max-seconds 5400 --episode-limit 0 \
  --seeds 9000-9003 --max-steps 0 --tasks '' --output /path/to/baseline.json
```

Model weights and training metadata are kept on `smolvla-ur12e-models-1795877809`. GPU-only cost estimates use the advertised Modal rate and do not include CPU, RAM, idle container time or storage. Do not publish or submit without team approval.
