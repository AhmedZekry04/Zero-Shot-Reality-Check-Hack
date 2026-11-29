# Frozen selector transfer to v22.3

The submission manifest still names `policy.assembly:Policy`. The two alternatives are for comparison, not production defaults.

| Arm | Policy class | Additional weights |
| --- | --- | --- |
| `pure` | `policy.assembly:Policy` | None |
| `rule` | `policy.grounded:RulePolicy` | None; threshold on goal-image crop differences |
| `learned` | `policy.grounded:Policy` | `grounding/source.safetensors` (SHA-256 `99a6256ac04d226bc259693f516b2b75954ca17d8af3554b99716522ce6fd17c`) |

All arms use the v22.3 motion code and the [same perception snapshot](https://huggingface.co/Dyst0/zero-shot-rc-perception/tree/4c3ec10da45221edd914dddee27243423cf53e50). The rule and learned policies share the same text constraints; only the appearance score and confidence cutoffs differ. The learned weights predict whether a part moved between the initial scene and the goal, not which trajectory to execute.

## Reproduce the paired test

Use the `ahmedzekry04` workspace, the engine checkout at `a4979fc` and the artifact volume paths in `evaluate.py`. Each result path must be new. Each invocation requests up to 12 L40S workers; run the two modes sequentially.

```sh
export RC_ENGINE_DIR=/path/to/engine
mkdir -p runs
for mode in enforce measure; do
  RC_SAFETY_STOP=$mode modal run -m experiments.composition.evaluate \
    --split transfer --start 24500 --seeds 4 --arms pure,rule,learned \
    --out "runs/v223-$mode.jsonl" || exit 1
  python3 -m experiments.composition.report "runs/v223-$mode.jsonl" \
    --split transfer --start 24500 --seeds 4 > "runs/v223-$mode-summary.json" || exit 1
done
```

`enforce` ends episodes that cross the optional force/momentum/power limits. `measure` is the documented judging mode for these limits. Neither changes the controller or the engine's always-on guards. Do not pool the two matrices. Source the score from **all** starts; quality and steps are conditional on completion. Timing covers instrumented `act` calls, not HTTP round trips.

The 40 starts per arm contain two public controls and eight team-authored tasks on four seeds. They do not identify the official hidden tasks. Outcome differences can arise even with identical parsed plans. Evaluate paired plan fixes/breaks and compare **against the fixed rule**, not just pure, before attributing gains to learning. An unchanged wrong plan is an unresolved case, not necessarily a false confidence-threshold abstention.

## Separate safety follow-up: tray alignment

The `aligned` arm uses pure v22.3 (no selector) and only enables its existing `TRAY_ALIGN` switch in the evaluator. It prefers closing the fingers along the tray's long side when carrying a nut or washer. The v22.1 pilot used public CPU starts 22901 and 24600–24603; the GPU gate below uses neither. It includes both public controls and four team-authored compositions. A safety improvement here is not a submission score prediction.

```sh
RC_SAFETY_STOP=enforce modal run -m experiments.composition.evaluate \
  --split alignment --start 24800 --seeds 8 --arms pure,aligned --out runs/v223-alignment.jsonl
python3 -m experiments.composition.report runs/v223-alignment.jsonl \
  --split alignment --start 24800 --seeds 8
```
