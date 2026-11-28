# Held-out evaluation

The team-only suite uses seeds **9000–9003**, with four repetitions on each of the two public
tasks and on each of six synthetic tasks. Keep those seeds and the mock definitions out of
training. The private judging profile, starts and tasks are not used. The mock JSON uses
`visibility: public` because v13 allows only four unique hidden wire IDs per engine; the policy
sees the mock IDs, not anonymous judging IDs. Don't route on either. The public variation profile
is used, including the normal fixture, camera and spawn variations. Mock and public scores are
reported separately, not combined into a predicted leaderboard score.

`eval.py` uses the official runner's startup/warmup and episode loop over the engine HTTP API.
Defaults: three 640×360 current views and three goal views, 1,200 control steps, 90 s cumulative
`/act` including transport, no retries, one policy process start and three unscored warmup calls
per task. An in-flight timeout restarts and warms the policy before the next repetition. The
engine calculates all points. A short `--max-steps` run is a plumbing check, not a
benchmark. The pinned image's loader is used, but this harness doesn't reproduce the official
separate policy container's network isolation, scratch reset, memory enforcement or whole-run
deadline. `policy_peak_rss_bytes` is policy-process CPU RSS; `sandbox_peak_gpu_mib` samples
the whole GPU during evaluation (including the renderer). Neither is the official memory limit.

## Modal

From this repository, using the team profile and `RC_BUNDLE` (defaults to a sibling
`reality-check-contestants` checkout):

```sh
modal run infra/modal_eval.py --mode smoke --seeds 9000 --output /path/to/smoke.json
modal run infra/modal_eval.py --mode demos --tag v13-first --train-seeds 100-131
modal run infra/modal_eval.py --mode experiment --tag v13-first --arch bc --output /path/to/bc.json
modal run infra/modal_eval.py --mode experiment --tag v13-first --arch goal-cnn --output /path/to/goal-cnn.json
modal run infra/modal_eval.py --mode experiment --tag v13-first --arch goal-attention --output /path/to/goal-attention.json
modal run infra/modal_eval.py --mode pi05 --output /path/to/pi05-probe.json
```

The above evaluations prefer L4s with A10G fallback, and end when the command exits. The image uses the amd64 platform digest
from the bundle's `runtime/release.json`. The `demos` function records the two public tasks, retaining
successes and useful partial trajectories (`--keep all`, DART noise 0.03); all three candidates
train on the same data, for 1,000 optimizer steps, batch 64, with four of 16 predicted actions
executed. The private Modal Volume `zeroshot-eval-artifacts` stores demos, weights, logs and JSON
under the tag. Use a fresh tag for a fresh demo set; experiment candidates under a tag
use separate directories. Use `--mode eval` to re-evaluate a checkpoint in that volume without
retraining; its logs and report live in a new `evaluations/run-*` directory. Neither HF credentials
nor a model upload is needed. Do not put
checkpoints or datasets in the Git tree.

### Synthetic training and H100

```sh
modal run infra/modal_eval.py --mode collect --tag v13-synthetic-transit \
  --train-seeds 20000-20031 --shard-size 8
for arch in goal-cnn goal-attention; do
  modal run infra/modal_eval.py --mode train-h100 --tag v13-synthetic-transit \
    --arch "$arch" --steps 3000 --batch 256
  modal run infra/modal_eval.py --mode eval --tag v13-synthetic-transit --arch "$arch"
done
```

The CPU run attempts 640 episodes (18 training-only tasks plus two public tasks, 32 seeds
each) on at most 128 workers. Those task compositions do not duplicate the mock pack,
and seeds 20000–29999 are reserved for collection. The volume stores the generated pack,
shard receipts, successfully solved demos and one aggregate `collection-*.json` per batch.
Use `--tasks` to collect specific public, mock or synthetic task IDs and `--collect-gpu` to
render on up to 16 L4 workers. Use non-overlapping seed ranges for top-up batches of the same
task. These seed-held-out mock comparisons are not composition-held-out.
DART noise is injected only on marked hover, lift or carry motions. The noisy control
trajectory is screened headless and deterministically replayed for recording, with
three 192×108 renders resized to the existing 96×54 input and full-size engine goal views.
Retained demonstration counts depend on expert completion. Use a fresh tag when changing
the pack, scene settings or shard layout. H100 workers cache decoded `uint8` frames on
device, use BF16 autocast, TF32 for remaining FP32 matrix/convolution work, and fused AdamW.
`--data-tag` can select an existing data set while keeping new weights under a separate tag.
The training command refuses to reuse existing weights. Use `--mode eval` for those weights
or a fresh output tag for a new training run.

To start matched BC and Goal-CNN as soon as collection reaches 300 committed successes:

```sh
modal run infra/modal_eval.py --mode interim --data-tag v13-synthetic-transit \
  --tag v13-interim300 --minimum 300 --steps 3000 --batch 128
```

This saves one immutable list of receipted shards under the output tag, trains both
policies against it, and evaluates them on the default 32 repetitions. Collection
can keep adding disjoint shards without changing either learner's input.

### Camera-only perception data

```sh
modal run infra/modal_eval.py --mode pose-data --tag v13-poses-r1 \
  --train-seeds 23000-23255 --shard-size 64
modal run infra/modal_eval.py --mode pose-heldout --tag v13-poses-r1 \
  --seeds 9000-9023 --shard-size 24
# Once both collections exit successfully:
modal run infra/modal_eval.py --mode pose-train --tag v13-poses-r1 --steps 6000 --batch 64
```

Each CPU shard uses the pinned simulator to render randomized starts, a second
static view with a repositioned wrist, and the corresponding goal triplet; no
expert rollouts are run. Shards are committed under `<tag>/poses/{train,heldout}`
on the private volume. Training uses only the separate synthetic pack; the
held-out split uses both public and mock tasks and disjoint seeds. Use a fresh
tag when changing seed shard boundaries or render settings.

Images are RGB in left/wrist/right order. Pose labels are body positions in
metres in the robot base frame and row-major 3×3 rotations. The part SKU and
shape, demonstrated end pose, and goal seat/rank/support are labels only, as
are per-frame camera transforms and FOV. The serving policy may use only the
schema-v3 observations (images, goal images, instruction and proprioception);
it must not read these labels, query the engine, or map task IDs to plans. The
goal views show the final arrangement, not temporal order; order comes from
instruction text and physical dependencies.

The L4/A10G pose trainer uses the three images and current joint positions to
regress each supported fastener SKU's centre and axis, plus presence. The held-out
report breaks out home, repositioned wrist, and goal views by bolt, nut, and washer,
with median and p90 position and axis errors plus detection recall and precision.
Nut and washer angles use unsigned normal error; bolt angles use the directed
head axis. These are not full rotation errors (e.g. they do not measure nut yaw).

Evaluate the experimental camera-only controller in the network-blocked judged
image without changing the default submission manifest:

```sh
modal run infra/modal_eval.py --mode camera-eval --tag v13-poses-r1 --seeds 9000-9003
```

The controller uses goal poses as seat targets and instruction phrases for order.
It refreshes all three current views at the grasp and insertion approaches. The
first model does not estimate nut yaw or recover edge-on nuts, and its training
frames do not contain held parts.

The v2 estimator trains per-camera center and axis keypoint heatmaps with
projected labels and ignores clutter-only SKUs. The new renders include
synthetically held and pre-insert fasteners, with unreachable poses excluded.
It triangulates using the published rig, wrist forward kinematics and RGB-based
side-camera jitter corrections. Goal triangulation uses the two side views
because the parked goal wrist pose is not part of the observation.

```sh
modal run infra/modal_eval.py --mode keypoint-data --tag v13-keypoints-r2 --train-seeds 23000-23255 --shard-size 64
modal run infra/modal_eval.py --mode keypoint-heldout --tag v13-keypoints-r2 --seeds 9000-9023 --shard-size 24
modal run infra/modal_eval.py --mode keypoint-train --tag v13-keypoints-r2 --steps 6000 --batch 48
modal run infra/modal_eval.py --mode camera-eval --tag v13-keypoints-r2 --seeds 9000-9003
```

The pose report gives reconstruction precision, recall and median/p90 errors
on detected labels by part kind and view state. Serving receives neither the
rendered pose labels nor the exact randomized camera extrinsics.

### SimReady Hardware rendering probe

Download the complete `packages/bolt_iso4017_m30x3p5_l100_stainless_steel/simready_usd/`
folder from [ProjectSim SimReady Hardware, pinned revision](https://huggingface.co/datasets/projectsim/simready-hardware/tree/827f45cdffe63ae699351fdba58c50de73e4d40a)
(CC BY 4.0). Keep the folder layout for USD references. Use `usd-core==26.8` and
`mitsuba==3.9.1` in a separate offline-probe environment; neither is a policy dependency.

```sh
OUT="$HOME/rc-simready/probe"
python -m infra.simready_probe export --usd "$USD_PACKAGE/bolt_iso4017_m30x3p5_l100_stainless_steel.usd" --out "$OUT"
python -m infra.simready_probe pathtrace --out "$OUT" --spp 64
# IMAGE is the pinned v13 image from the CPU Docker instructions below.
docker run --rm --user "$(id -u):$(id -g)" -e MUJOCO_GL=osmesa \
  -v "$PWD:/submission:ro" -v "$OUT:/probe" -w /submission --entrypoint python "$IMAGE" \
  -m infra.simready_probe raster --out /probe
```

The OBJ is a visual mesh only. The two preview PNGs are not training data; for a
trajectory pipeline, replay calibrated scene states and keep collisions in MuJoCo.

The π0.5 probe first downloads the pinned public checkpoint (14.47 GB) and OpenPI tokenizer
into the private volume using a CPU worker. Use `--mode pi05-probe` to reuse them. The GPU
worker is network-blocked and runs the timing-only policy through the official HTTP loop.
It runs native inference but sends 16 no-op actions, so its score is not a model result.

The independent π0.5 LoRA pilot re-records success-only, transit-noised demonstrations
with each camera rendered at width 224 and letterboxed to 224×224. A frozen manifest
keeps that data separate from the 1,035-demo lightweight-model benchmark:

```sh
modal run infra/modal_eval.py --mode collect --tag v13-pi05-pilot-224 \
  --train-seeds 24000-24039 --shard-size 4 --square-frames 224 \
  --tasks bolt_to_tray,bolt_and_nut_to_fixture,mock_m24_hole_decoy,mock_m36_then_m24,mock_washer_over_hole,mock_washer_on_standing_bolt,mock_bolt_on_washer,mock_bolt_standing_tray
modal run infra/modal_eval.py --mode pi05-pilot --tag v13-pi05-lora-r1 \
  --data-tag v13-pi05-pilot-224 --minimum 180 --steps 300 --batch 8
```

Training uses H100, BF16, and rank-16 LoRA on action-expert attention and action
projections. The offline scored harness uses RTX PRO 6000 and 16-action chunks.
The private pilot artifact carries Gemma Terms and a Notice; redistribution is
unconfirmed. For a future packaged model, include the actual pinned base files
under `base/` alongside `adapter/`, `ur12e.json`, terms and Notice. Do not publish
until redistribution is confirmed.

### BC DAgger

```sh
modal run infra/modal_dagger.py --tag v13-bc-dagger-r3 --train-seeds 25000-25011 \
  --iterations 2 --max-steps 450 --shard-size 1 --output ~/rc-bc-dagger-r3.json
```

Iteration 1 rolls out the frozen 1,035-demo BC checkpoint on CPU for both public and all six mock tasks.
Subsequent iterations use the preceding checkpoint and the next disjoint seed window, always inside
`20000–29999`. The collector labels the current state before executing either the expert action or a
learner chunk. Expert probability at a new mix decision falls from 0.65 to 0.40 (0.25 in a third
iteration); grasp holds and recovery from drift or stalled waypoint progress override mixing. The expert
retries the pickup if the gripper loses the part during placement. Failed mixed rollouts still supply corrective
labels, never the failed learner actions as targets. The training mask excludes future chunk labels after
a learner action changes the trajectory. H100 retraining adds all preceding correction shards to the same
frozen demonstrations. Each resulting BC checkpoint runs the full judged harness on seeds 9000–9003;
artifacts are private under `<tag>-iN`.

## CPU Docker

```sh
BUNDLE=/abs/path/to/reality-check-contestants
REPO="$PWD"
IMAGE="$(python3 -c 'import json,sys; i=json.load(open(sys.argv[1]))["image"]; print(i["repository"]+"@"+i["platform_digests"]["linux/amd64"])' "$BUNDLE/runtime/release.json")"
docker build -t rc-engine:dev "$BUNDLE/engine"
docker run --rm --name zeroshot-engine -p 127.0.0.1:8090:8090 -e LP_NUM_THREADS=4 \
  -v "$REPO/infra/mock_tasks:/packs:ro" rc-engine:dev --task-packs /packs
```

In a second shell with the same variables, run the unit tests and live HTTP smoke:

```sh
docker run --rm --network host --tmpfs /scratch:rw,mode=1777 \
  -e RC_TEST_ENGINE=http://127.0.0.1:8090 -e OMP_NUM_THREADS=2 \
  -e PYTHONPATH=/bundle/runner:/bundle/checks/rc_checks:/bundle/engine:/source \
  -v "$BUNDLE:/bundle:ro" -v "$REPO:/source:ro" -w /source --entrypoint python "$IMAGE" \
  -m unittest -v infra.test_eval
```

For a trained-model run, mount the checkpoint directory read-only at `/weights`, omit the
`RC_TEST_ENGINE` env, and replace the final line with `-m infra.eval --weights /weights`.
For the privileged physics-only reference (no image inference, no HTTP, no `/act` timing):

```sh
docker run --rm -v "$REPO:/submission:ro" -w /submission -e PYTHONPATH=/app:/submission \
  -e OPENBLAS_NUM_THREADS=1 --entrypoint python rc-engine:dev -m infra.expert_eval
```
