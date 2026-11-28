# Recorder-v2 imitation scout

Volume: `zeroshot-eval-artifacts:/recorder-v2/a4979fc-recorder-v2-5k-01aea73/`.
The scout is **paused at 495 kept episodes**, not a 5,000-episode training set.
Collection uses the a4979fc practice engine with EGL and expert `01aea73`.
Only the 18 training compositions are eligible; the held-out mock tasks are excluded.
Do not resume the remaining collection until the faster expert lands.

To audit a local copy, keep `dataset.json`, `receipts/`, and `shards/` together
and run `python -m tools.audit_recorder_v2 /path/to/collection /path/to/audit-output`
from the repository root. Open only receipt-listed paths from
`infra.recording_schema.archive_paths(root)` with `numpy.load(..., allow_pickle=False)`.
Keep each seed together and respect `chunk_start`; see [the schema](../recorder_v2.md).

The two waves kept **495/543** successful episodes, with **0 protective stops**
and **225,320 retained frames** (40,276,047,603 compressed shard bytes).
Idle was 31.53% before filtering and 25.33% in retained frames. Kept/attempted
by family: standing bolt 88/110, washer over hole 93/102, washer on bolt 96/96,
bolt on washer 33/36, insert with decoy 92/106, and multi-nut 93/93.
Insert with decoy retained the most idle frames (37.21%).

Wave wall times were 2,031.30 s (`ap-kdQhT5OwtFqw2JU9vdAblf`) and 1,390.41 s
(`ap-kuTkYk46jKNlig74zcQlK2`), with overlap. Final audit app
`ap-xSvsijkpOGNTolEXuPaCnS` validated all receipt-listed shards and produced
18 projection overlays across all six families; see `scout-audit/` on the volume.
Four sampled first-wave overlays showed no obvious offset on visible parts.
This is a visual spot check, not a calibration accuracy estimate.
