# Recorder-v2 imitation scout

Volume: `zeroshot-eval-artifacts:/recorder-v2/a4979fc-recorder-v2-5k-01aea73/`.
This is the **first-wave audit snapshot**, not a 5,000-episode training set.
Collection uses the a4979fc practice engine with EGL and expert `01aea73`.
Only the 18 training compositions are eligible; the held-out mock tasks are excluded.
The bounded follow-up shares this volume path. Use its published card and matching
receipts once available rather than mixing the wave-one card with newer receipts.

To audit a local copy, keep `dataset.json`, `receipts/`, and `shards/` together
and run `python -m tools.audit_recorder_v2 /path/to/collection /path/to/audit-output`
from the repository root. Open only receipt-listed paths from
`infra.recording_schema.archive_paths(root)` with `numpy.load(..., allow_pickle=False)`.
Keep each seed together and respect `chunk_start`; see [the schema](../recorder_v2.md).

Wave one kept **200/216** successful episodes, with **0 protective stops** and
**101,541 retained frames** (17,829,171,868 compressed shard bytes). Idle was
29.01% before filtering and 22.92% in retained frames. Kept/attempted by family:
standing bolt 28/36, washer over hole 33/36, washer on bolt 36/36, bolt on washer
33/36, insert with decoy 34/36, and multi-nut 36/36. Collection took 2031.3 s
in Modal app `ap-kdQhT5OwtFqw2JU9vdAblf`. Audit app `ap-eHy1f4cOp69MnTKWfSct80`
validated all receipt-listed shards and produced 18 projection overlays across
all six families. Four sampled overlays showed no obvious offset on
visible parts; this is a visual spot check, not a calibration accuracy estimate.
