# Perception A/B on v17.1

The policy base is `c228b47aa94b69be1c45f15733cd82c5831b1e62`. Place the complete snapshot of
`Dyst0/zero-shot-rc-perception@4c3ec10da45221edd914dddee27243423cf53e50` in
`v171/pure/weights` on the `zeroshot-eval-artifacts` volume in the selected Modal workspace.
Point `RC_ENGINE_DIR` at the **engine directory containing `rc_engine/`** from practice pack a4979fc.
Use this experiment branch, or restore `policy/` from `c228b47` in a disposable
checkout. The harness checks all v17.1 policy sources and refuses other revisions.
The local machine needs the Modal client; the evaluation image provides runtime dependencies.

```sh
export PYTHONPATH=. RC_E2E_GPU=L4 RC_E2E_MAX=3
export RC_ENGINE_DIR=/path/to/practice/engine
mkdir -p runs
TASKS=h_nut_pocket,h_two_nuts_ordered,h_bolt_hole,h_bolt_tray,h_nut_tray,h_bolt_and_nut,bolt_to_tray,bolt_and_nut_to_fixture

# Input: shard_*.npz with jpeg, lengths, labels. Keep complete (variant, seed)
# scenes together; all demonstration seeds must be >= 30000.
modal run -m infra.perc.fit_v171 --train-path v171/data/pilot --val-path v171/data/holdout \
  --out v171/dataset-a --epochs 5

modal run infra/claude_e2e.py --tasks "$TASKS" --seeds 9000-9015 \
  --weights v171/pure/weights --candidate v171/dataset-a/weights --out runs/paired.json
python -m infra.paired_report runs/paired.json --tasks "$TASKS" --seeds 9000 9015 --csv runs/paired.csv
```

The fit starts from the pure detector with a frozen encoder and decoder. Only
inventory heads are updated. It copies the rest of the snapshot without modification.
For classification-only adaptation, also pass `--hard-train` and `--hard-val` with
separate directories of additional start-view shards. The two training sources
then receive equal expected sample weight; offsets, height, axis and yaw heads stay frozen.

The six `h_*` tasks are team-created scenarios, **not** organizer hidden tasks.
Points include failures; steps and quality are averaged over completions only.
The report rejects missing, duplicate or error rows and mixed devices or step
budgets within a comparison. For multi-setting sweeps, pass the same `--env`
list to both commands; all requested settings must be present and are reported separately.
Its percentile interval resamples whole seeds, retaining all tasks and both arms.
To test direct-bore release independently, use a disposable checkout of this
experiment based on v17.1, `git apply infra/v171-direct-bore.patch`, and pass
`--env ';ZS_DIRECT_BOLT_PARTIAL=1'` with tuning seeds. Do not apply it to the
shipping policy or to v18. The harness rejects this arm if the patch is missing.

Optional frame diagnostics in the judged image, with the selected weight tree at `/weights`:

```sh
PYTHONPATH=. RC_WEIGHTS_DIR=/weights python infra/perc/frame_metrics.py /path/to/holdout
```

Scene labels and simulator truth are for training and evaluation only. Submission
loads the original schema-v3 policy and reads no episode indexes or labels.
