# Zero-Shot — Reality Check evaluation harness + v21 policy

Team Zero-Shot's scripted perception + skills policy for the Reality Check hackathon (UR12e + Robotiq 2F-140 in
MuJoCo, schema v3), and the harness we evaluate it with. Weights: Hugging Face `Dyst0/zero-shot-rc-perception`
(revision `4c3ec10da45221edd914dddee27243423cf53e50`) — download and place them as described below.

## Layout

- `policy/` — the policy (`policy.assembly:Policy`). Behaviour switches are `ZS_*` environment variables with
  defaults in the module headers.
- `infra/claude_e2e.py` — Modal app: runs repetitions in the judged image (`ghcr.io/lucasucal/rc-policy:v13`) with
  the official engine, protective stops enforced, per-rep goals/precision/steps.
- `infra/warm_e2e.py` + `infra/warm_run.py` — a warm GPU pool (deploy once) and its client; `--detach NAME` runs a
  sweep cloud-side and writes `results/NAME.json` to the `zeroshot-eval-artifacts` volume.
- `infra/mock_tasks/*.json`, `infra/stress_tasks/` — task packs in the engine's task format (coverage, suite, washer
  and bolt families; stress tasks use `RC_PROFILE=eval`).
- `localrun/run_local*.py` — run repetitions locally in the judged image with docker (GPU, ~2 workers on 6 GB).

## Quick start

```sh
# Modal volume with weights: perc/final2/weights (= the HF snapshot)
modal volume create zeroshot-eval-artifacts
modal volume put zeroshot-eval-artifacts <hf-snapshot-dir> /perc/final2/weights

# one-off sweep: arms are ';'-separated, each arm is ','-separated K=V (ZS_* switches, RC_PROFILE=eval, ...)
modal run infra/claude_e2e.py --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 9000-9015 \
  --weights perc/final2/weights --env ";ZS_REFINE_GATE=0" --out runs/ab.json
#   RC_E2E_GPUS=cpu for CPU containers; RC_E2E_ALT=<other checkout> + RC_CODE=alt arm compares code versions

# warm pool (fast iteration)
RC_WARM_GPUS=L4,A10G,L40S RC_WARM_MIN=0 RC_WARM_MAX=32 modal deploy infra/warm_e2e.py
python infra/warm_run.py --tasks h_nut_pocket,h_bolt_hole --seeds 9000-9031 --weights perc/final2/weights \
  --env ";ZS_J6_STEP=0.025" --detach my_sweep
modal volume get zeroshot-eval-artifacts results/my_sweep.json .
```

Local (judged image, docker + NVIDIA GPU): see `localrun/run_local2.py` (jobs file `[[task, seed, env, weights], ...]`);
mount this checkout at `/submission`, the engine at `/opt/rc-eval`, weights at `/artifacts/perc/final2/weights`.

## v21 policy highlights

- Speed: wrist joints 0.045–0.05 rad/step, other joints 0.035, linear 0.4 m/s, flange guard 0.45 m/s; the wrist
  turn overlaps the carry; resets/retreats flow through; survey images on arrival.
- Hover fixture refine rejected when it moves > 5 mm from the survey while a head-gripped bolt hangs in view.
- Head-gripped bolts keep the grasp-time offset (no in-hand re-aim); M16 bolts get segmented tip-pivot straightening.
- Bolts released with the tip ~25 mm inside the bore; nuts aligned by a wrist-camera servo with an eased release.
