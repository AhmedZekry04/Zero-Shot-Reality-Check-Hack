# Public task 2 precision experiments

The policy at the root of this branch runs the **10 mm M16 release candidate** on `bolt_and_nut_to_fixture`. The [report](report.md) compares it with the v22.5 submission and describes the extra completion failure on holdout. The baseline is commit `3ffca61c17ef86a68323f5129e9239c7f070d5a3` on `submission`.

The six completed phases are `screen` (both slowdown variants), `approach`, `depth`, `order`, `mouth` and `mouth_holdout`. Each has a paired comparison JSON. [scores.jsonl](scores.jsonl) contains the 208 individual scores, precision limits and placement errors. The policy changes and the evaluation-only CUDA loader are in [patches](patches).

To reproduce a phase, fetch the `submission` branch if the baseline commit is missing. Use Python 3.10+, Git and an authenticated Modal CLI. Set `RC_PRECISION_ASSETS` to a directory containing the contestant pack's `reality-check-practice/engine/rc_engine` and a `weights` directory with the contents of `Dyst0/zero-shot-rc-perception` at revision `4c3ec10da45221edd914dddee27243423cf53e50`.

Run these commands from this directory, substituting the same phase in all three commands.

```shell
python prepare.py mouth_holdout
python -m modal run modal_eval.py --phase mouth_holdout
python compare.py mouth_holdout
```

The preparation step rebuilds the evaluated policy trees under `.build/`. The Modal runner pairs the baseline and candidate on the same GPU and caches each completed episode under `episodes/`.
