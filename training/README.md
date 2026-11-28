# Fastener demo generation

The generator runs privileged MuJoCo physics separately from the policy. Point it at the practice bundle's **engine directory** (the directory containing `rc_engine/`). The organizer's zip is preferred: its gripper mounting differs from the GitHub engine. Do not mix engine versions under the same run name.

## Modal

Run from the policy repository root with Modal configured for the shared workspace:

```sh
RC_ENGINE_DIR=/path/to/practice/engine modal run -m tools.modal_demos \
  --run zip-pilot --seed-start 100 --seed-stop 105 --episodes-per-variant 5 --combine
```

Seeds are half-open. Use disjoint ranges per person in the same run, and set `--episodes-per-variant 0` to exhaust a range. Otherwise it caps attempts, not successes. `--variants` accepts a comma-separated list from `tasks.json`. Use `--seeds-per-worker` to cap the length of an individual worker shard. Each shard writes a report, a LeRobot dataset if it has successes, and three example PNGs (one per camera) to the `zeroshot-lerobot-demos` Modal Volume under `/RUN/shards/`. Merge completed shards with:

```sh
modal run -m tools.modal_demos --run zip-pilot --merge-only
modal volume get zeroshot-lerobot-demos /zip-pilot/merged ./zip-pilot
```

GPU workers try L4, A10, and T4 in order and require an NVIDIA EGL context. Override the list with `RC_DEMO_GPU=L4,A10,T4` or specify a single type such as `RC_DEMO_GPU=any`. For a CPU-only OSMesa comparison, run the same command in parallel with a different run name and `--backend cpu`. The logs and shard reports identify the actual OpenGL renderer.

For a balanced baseline, use a fresh run name and a wider seed range:

```sh
modal run -m tools.modal_demos --run zip-baseline --seed-start 10000 --seed-stop 10400 \
  --successful-per-variant 44 --combine
```

With a success quota, each variant uses one worker and consumes only as many seeds as needed. This overrides the attempt cap and the shard size; reaching the end of the seed range below quota prevents automatic merge.

The pilot's active GPU-hours sum worker generation durations and exclude image build and queueing. Divide an episode target by **successful** episodes/GPU-hour, then multiply by the workspace's hourly GPU, CPU, and memory rates; a task without successes has no scaling estimate. A balanced training set may cost more than the aggregate extrapolation if hard variants are underrepresented.

## Local and data contract

With MuJoCo 4.0.1 and LeRobot 0.7 in the interpreter, the same recorder can run locally:

```sh
MUJOCO_GL=osmesa python -m tools.generate_demos --engine-dir /path/to/practice/engine \
  --variants train_m33w_bore_m16 --seed-start 100 --seed-stop 101 --out /path/to/output
```

The 23 training variants cover legal fit pairs for the seven primary kit parts, all seven tray placements, washer stacking and ordered two- and three-part tasks. M12–M20 nuts and washers are clutter, not separate task targets. The wider profile uses the practice engine's collision rejection and rejects seat centers outside its spawn reach. The four room assets vary wall appearance; the tabletop's existing texture is tinted, not replaced.

The dataset uses three 640×360 RGB videos at 20 Hz. A failed screening attempt is not recorded. A successful rollout is replayed with the same seed and action noise; the generator rejects a replay that changes the outcome or frame count. The observation is from the noisy trajectory, but the arm label is the predicted next measured absolute joint pose after a clean, one-step MuJoCo servo rollout from the same state. The gripper label is the current command. Shard reports and merged `dart_provenance.json` track the noise configuration and realized RMS.

The real LeRobot dataset has the same absolute next-measured target convention; training can use `tools.train_augment.measured_delta` for both sources if it needs deltas. Use `augment_rgb` on decoded frames from either source during training only. Start with 10–20% real samples and evaluate on held-out scenes and task compositions before claiming a benefit from the wider variation.

## Optional extra distractors

Pass `--extra-distractors` on Modal or `--distractors training/distractors/manifest.json` locally. The trainer still sees 0–4 clutter bodies per episode; the larger candidate pool cannot replace the exact kit meshes or add parts of the same kind as the task objects. Use a separate run name to measure the effect of extra clutter.

The 12 assets are adapted from [SimReady Hardware](https://huggingface.co/datasets/projectsim/simready-hardware) by Project Sim (Kaedim), revision `827f45cdffe63ae699351fdba58c50de73e4d40a`, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: exported and centered USD visual meshes as OBJ, decimated large meshes, and added practice-engine collision proxies and manifest metadata. Reproduce from the downloaded dataset:

```sh
uvx --python 3.12 --with usd-core==26.11 --with numpy --with fast-simplification==0.1.13 \
  python -m tools.convert_distractors /path/to/simready-hardware /path/to/new/output
```
