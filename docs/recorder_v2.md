# Recorder v2

The guarded expert runs against the published `a4979fc` practice engine. Each
successful, stop-free episode is screened headlessly and replayed with the same
seed and transit-only DART noise. The writer rejects a divergent replay. Labels
are the clean guarded command for the live pre-action state, not the executed
perturbed command and not the next measured absolute joint position.

## Shards

One compressed NPZ per episode: `shards/<task>/<seed>.npz`. Array rows other
than `goals` and `goal_eps` share the retained-frame axis `N`. `P` includes all
task objects and active clutter; `G` includes every episode goal. Both counts
are fixed within a shard and can vary across episodes.

| Fields | Type and shape | Meaning |
|---|---|---|
| `imgs`, `goals` | uint8 `[N,144,256,9]`, `[1,144,256,9]` | Packed RGB channels in wrist, left, right order; one goal triplet per episode |
| `props`, `acts` | float32 `[N,7]` each | Measured joints + gripper; guarded joint deltas + target gripper |
| `eps`, `goal_eps`, `step`, `instr` | int64 `[N]`, int64 `[1]`, int64 `[N]`, Unicode `[N]` | Seed IDs, original zero-based control step, official-style instruction |
| `chunk_start`, `idle` | bool `[N]` each | Start of a contiguous run; idle label under the command threshold |
| `part_name`, `part_id` | Unicode `[N,P]` each | Instance ID and kit SKU |
| `part_size_mm`, `part_clutter` | int16 and bool `[N,P]` | Bolt shank diameter or nut/washer hole diameter in mm; clutter flag |
| `part_pose`, `part_state` | float32 `[N,P,7]`, Unicode `[N,P]` | World xyz (metres), MuJoCo quaternion wxyz; orientation state (lying, standing, leaning, on_edge) |
| `fixture_pose` | float32 `[N,3]` | World x, y and yaw in radians |
| `goal_target_pose`, `goal_part` | float32 `[N,G,7]`, Unicode `[N,G]` | Seat target xyz + wxyz (including live part-relative seats), indexed by goal |
| `active_goal`, `phase` | int64 `[N]` each | Active goal index (-1 during final settle); phase ID in `dataset.json` |
| `camera` | float32 `[N,3,13]` | World xyz, row-major 3×3 MuJoCo camera rotation, vertical FOV in degrees |

An idle run uses successive commands in the same hold phase with unchanged
gripper target and no joint command above 0.001 rad. At most five idle rows of
each run are kept. Never train a chunk past the next `chunk_start`: the original
step indices are not renumbered. Keep the entire episode together for train/val
splits. The BC loader downsamples only its input copy for existing weights and
models; keypoint training reads the 256×144 current observations and labels
from the same archive. Point BC's `--data` or keypoint training's `--train`
at the collection directory containing `dataset.json`.

## Provenance and pilot

Deep Research writes `recorder-v2/<tag>` on `zeroshot-eval-artifacts`.
`receipts/<task>.json` lists attempted, failed, stopped and retained episodes,
frame and idle counts, seed interval and shard files. Consumers should use
only receipt-listed shards. `dataset.json` is written after validating the
receipts. It records the collection tag, engine and expert commits, policy
image digest, backend, pixel comparison, fields, phase IDs, camera layout,
resolution, instruction style, idle definition and per-family quotas/counts.

The pilot reserves the half-open seed interval `[60000, 60684)`, separate from the
9000–9003 held-out benchmark, the old RL-ground-zero 20000–21199 range,
the new 30000–39999 allocation, and historical 40000-series shards. Only the
18 training compositions are eligible; no mock or public benchmark task is
collected. Do not reuse a tag or launch a larger run without approval.

```sh
RC_BUNDLE=/path/to/a4979fc/reality-check-practice modal run -m infra.modal_recorder_v2 \
  --tag a4979fc-v2-pilot --output /path/to/dataset.json
```
