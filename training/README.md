# Fastener demo generation

The generator runs privileged MuJoCo physics separately from the policy. Point it at the organizer's **60b22ac practice engine** (the directory containing `rc_engine/`); the earlier **a4979fc** engine is byte-identical. The generator requires HOME goal capture, the 7π/8 mount, the narrowed spawn bounds and the always-on SafetyBox. Do not use demonstrations from older engines.

## Modal

Run from the policy repository root with Modal configured for the shared workspace. The generator uses the shared, safety-previewed expert and exports LeRobot plus recorder-v2.

```sh
RC_ENGINE_DIR=/path/to/practice/engine modal run -m tools.modal_demos \
  --run pack2-pilot --seed-start 31000 --seed-stop 31005 --episodes-per-variant 5 --combine
```

Seeds are half-open. For new production data, allocate disjoint ranges within `[30000, 40000)`; never use evaluation seeds `0–3` or `9000–9003`. Set `--episodes-per-variant 0` to exhaust a range. Otherwise it caps attempts, not successes. `--variants` accepts a comma-separated list from `tasks.json`. Use `--seeds-per-worker` to cap the length of an individual worker shard. Each shard writes a report, a LeRobot dataset if it has successes, and three example PNGs (one per camera) to the `zeroshot-lerobot-demos` Modal Volume under `/RUN/shards/`. Merge completed shards with:

```sh
modal run -m tools.modal_demos --run pack2-pilot --merge-only
modal volume get zeroshot-lerobot-demos /pack2-pilot/merged ./pack2-pilot
```

Modal defaults to the H100 backend, with up to 48 separate EGL processes packed into a 32-core, 64 GiB container per GPU. `--processes-per-gpu` controls packing and `RC_H100_MAX_CONTAINERS` caps concurrently provisioned containers. `--sweep-process-counts 8,16,32,48` records throughput and sampled GPU utilization for each packing level under a separate run name.

An explicit `--backend gpu` selects the older single-process fallback list (`RC_DEMO_GPU=L4,A10,T4`), while `--backend cpu` uses OSMesa. The logs and shard reports identify the actual OpenGL renderer.

The historical a4979fc run `zip-a4979fc-h100-shared-baseline` predates the new seed allocation and used `[40000, 42000)`. The current Modal generation command rejects ranges outside `[30000, 40000)`.

With a success quota, the H100 backend divides each variant's quota and seed range into disjoint stripes (`--successes-per-process` sets the maximum successes per stripe). Other backends use one worker per variant. This overrides the attempt cap and the shard size; reaching the end of the seed range below quota prevents automatic merge.

Alternatively, pass `--family-quotas '{"bolt_bore":176,"nut_pocket":264,"tray":308,"washer_bore":132,"stack":44,"sequence":88}'` for all 23 variants. Family quotas split evenly over selected members, with remainders assigned by task ID; do not combine this option with `--successful-per-variant`.

After merging, a size-limited LeRobot subset can be built on the Volume without downloading the full dataset:

```sh
modal run -m tools.modal_demos --run pack2-pilot --subset-budget-bytes 1000000000
```

The subset prioritizes one whole episode per variant, then fills remaining space with the least expensive episodes by encoded video size. Its manifest records the full Modal path and its DART provenance maps each subset episode back to the full dataset.

The pilot's active GPU-hours sum worker generation durations and exclude image build and queueing. Divide an episode target by **successful** episodes/GPU-hour, then multiply by the workspace's hourly GPU, CPU, and memory rates; a task without successes has no scaling estimate. A balanced training set may cost more than the aggregate extrapolation if hard variants are underrepresented.

## Local and data contract

With MuJoCo 4.0.1 and LeRobot 0.7 in the interpreter, the same recorder can run locally:

```sh
MUJOCO_GL=osmesa python -m tools.generate_demos --engine-dir /path/to/practice/engine \
  --variants train_m33w_bore_m16 --seed-start 100 --seed-stop 101 --out /path/to/output
```

The 23 training variants cover legal fit pairs for the seven primary kit parts, all seven tray placements, washer stacking and ordered two- and three-part tasks. M12–M20 nuts and washers are clutter, not separate task targets. The wider profile uses engine collision rejection, checks part outlines against the spawn region, and rejects layouts without a joint- and box-constrained kinematic approach to each required part and seat. A level approach near a side edge can send wrist 2 out of the box even when the palm is inside. The layout check samples every arm origin along a nominal joint-space path from HOME to the approach pose; this is an early filter, not a guarantee that a differently oriented grasp or noisy execution is safe. The four room assets vary wall appearance; the tabletop's existing texture is tinted, not replaced.

The dataset uses three 640×360 RGB videos at 20 Hz. A failed screening attempt is not recorded. A successful rollout is replayed with the same seed and action noise; the generator rejects a replay that changes the outcome or frame count. The observation is from the noisy trajectory, but the arm component of the legacy LeRobot `action` is the predicted next measured absolute joint pose after a clean, one-step MuJoCo servo rollout from the same state. The gripper label is the current command. Both clean and DART-perturbed moves are previewed against the SafetyBox, including flange speed at physics substeps. Any engine protective stop is discarded and counted. Shard reports and merged `dart_provenance.json` track the noise configuration, realized RMS and goal-capture pose. Goal sample PNGs stay separate from LeRobot observations; real-data features are preserved alongside the extra simulation action fields.

Recorder-v2 is a separate archive under `recorder-v2/` in each shard and at `/RUN/recorder-v2/` on the Volume after merge. It records the **guarded clean joint command delta**, not the LeRobot next-measured absolute target; grip remains absolute. Each NPZ has 256×144 wrist/left/right views, separate HOME goal images, privileged part/fixture/camera/goal labels, and the original step and phase. No more than five unchanged-gripper idle rows at ≤0.001 rad are kept in each hold run. `chunk_start` marks gaps; the dense LeRobot timeline is untouched. `dataset.json` and the task receipts carry quota, seed, outcome, and source metadata.

Both exports pair each pre-step observation with `action.submitted_delta` (float64, exact submitted DART command), `action.commanded_target` (float64, HOME plus cumulative submitted arm deltas through that step), and `action.clean_delta` (float32, the nominal safety-guarded corrective delta before noise). If the engine applies additional target limits, its internal target can differ from the cumulative command; the recorder checks the engine target against the limit-adjusted prediction. All three are 7-vectors, ending with the absolute gripper command. In recorder-v2 they are additive fields, aligned with the retained rows; `acts` still equals `action.clean_delta`, and `action.measured_next` copies the legacy LeRobot `action`. The recorder's dense float64 `replay.submitted_delta` includes discarded idle rows: replay it from the same seed and settings, not the sparse training rows.

The BC trainer in the v13 policy image takes two local datasets. Download the LeRobot `meta/`, `data/`, and `videos/` directories from Hugging Face `w3joe/reality-check-dataset@v3.0`; by default the trainer looks in `~/data/reality-check-dataset-v3.0`. Pack 60b22ac lists 93 real episodes, but the published v3.0 snapshot at `39a058fa0a71ab0ae60dbdc14a83bab9e4964551` contains 90.

```sh
python -m tools.train_lerobot_bc --data /work/sim --real-data /work/reality-check-dataset \
  --real-fraction 0.15 --out /work/weights
```

It allocates 10–20% real samples in each batch and applies JPEG, blur and sensor noise to both sources only during training. Simulation defaults to `action.clean_delta` when available; real and legacy simulation datasets convert their next-measured absolute arm targets to deltas. Use `--sim-action measured` to force that conversion for simulation too. The gripper targets stay absolute. Whole episodes are held out for validation. `policy.bc:BCPolicy` can load the resulting checkpoint; the default starter entry point is unchanged. Evaluate on held-out scenes and task compositions before claiming a benefit from the wider variation.

## Optional extra distractors

Pass `--extra-distractors` on Modal or `--distractors training/distractors/manifest.json` locally. The trainer still sees 0–4 clutter bodies per episode; the larger candidate pool cannot replace the exact kit meshes or add parts of the same kind as the task objects. Use a separate run name to measure the effect of extra clutter.

The 12 assets are adapted from [SimReady Hardware](https://huggingface.co/datasets/projectsim/simready-hardware) by Project Sim (Kaedim), revision `827f45cdffe63ae699351fdba58c50de73e4d40a`, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: exported and centered USD visual meshes as OBJ, decimated large meshes, and added practice-engine collision proxies and manifest metadata. Reproduce from the downloaded dataset:

```sh
uvx --python 3.12 --with usd-core==26.11 --with numpy --with fast-simplification==0.1.13 \
  python -m tools.convert_distractors /path/to/simready-hardware /path/to/new/output
```
