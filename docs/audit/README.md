# Dataset QA

- [Dataset acceptance checklist](DATASET_ACCEPTANCE.md)
- [Pickup diagnosis](PICKUP_DIAGNOSIS.md)
- [Real dataset coverage and quality](REPORT.md)
- [Action semantics and controller contract](ACTION_SEMANTICS.md), [numeric audit](action_audit_results.md), and [ROS bag inventory](mcap_inventory.md)
- [Historical expert validation and BC pilots](expert/EXPERT_VALIDATION.md)

From the repository root, using a local copy of the pinned dataset and the two sampled bags listed in the inventory:

```sh
python tools/audit/action_audit.py --dataset "$DATASET" --out "$AUDIT_OUT"
python tools/audit/audit_metrics.py --dataset "$DATASET"
python tools/audit/inspect_mcap.py "$MCAP_SAMPLES"
```

`action_audit.py` also accepts `--download` to fetch only the pinned Parquet and metadata files. No datasets or model weights are committed here.

Use engine **`a4979fc`** for new simulation data. Require independently verified engine receipts before accepting the old 1,035-demo collection. Historical results here used a different bundle; they are useful for diagnosing pickup, not for certifying any current training data.

For a bounded numeric expert trace check, run `python -m tools.audit.validate_expert --help` in the approved engine environment. The validator checks that clean intended labels and submitted actions are distinct fields, observations bracket the submitted step, commanded targets accumulate separately from measured displacement, gripper values match the contract, and safety stops are explicitly marked. Its optional recorded image comparison is a direct expert rerun, **not** an oracle replay through the shared evaluation adapter. For policy evaluation use the shared [harness](../../infra/README.md) and held-out seeds.
