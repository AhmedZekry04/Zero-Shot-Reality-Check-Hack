# Path-traced re-rendering of expert trajectories (Modal)

Re-renders MuJoCo expert episodes (`tools/expert.py`) with a physically based path tracer and domain
randomisation, then writes `tools/train_bc.py`-format `.npz` files to a Modal volume. Labels (proprio,
actions, instructions) are copied unchanged from the expert, and only the pixels change. For the reasoning
behind this, see [`docs/isaac_synthetic.md`](../../docs/isaac_synthetic.md). Judging never runs anything in this folder.

## Pipeline

```
tools/expert.py ──► record_states.py (CPU, MuJoCo, no rendering)
                    ├─ traj/<task>/<seed>.npz   body poses per step + props/acts/instr + goal scene + visual params
                    └─ traj/usd/<scene>/        scene.usdc + textures + sky (mj2usd.py, once per compiled scene)
                         │
                         ▼
   render_cycles.py  (Blender Cycles, OptiX path tracing on RTX)  ◄─ default on Modal
   render_isaac.py   (Isaac Sim RTX PathTracing / RaytracedLighting) ◄─ for RTX hosts outside Modal's sandbox
                         │   replay body poses, 3 cameras at 640x360, DR on lights/materials/sky/room
                         ▼
   render/<run>/<task>_s<shard>_partNN.npz   imgs (N,54,96,9) uint8 wrist|left|right, props, acts, eps, instr,
                                             goals (E,54,96,9), goal_eps (E,)
```

| File | Role |
|---|---|
| `mj2usd.py` | Compiled MuJoCo model -> USD. Covers every visible geom (meshes and primitives), MuJoCo materials/textures as `UsdPreviewSurface`, the three policy cameras with exact MuJoCo pose and vertical FOV at 640x360, the lights, and the skybox as a lat-long dome |
| `record_states.py` | Runs the scripted expert and records world poses of all bodies per step, the goal-view scene and the episode's visual randomisation |
| `replay_common.py` | Shared DR helpers, the same JPEG q90 -> bilinear 96x54 post-processing as `tools/expert.py`, and the npz writer |
| `render_cycles.py` | Path-traced replay in Blender Cycles (`bpy` 5.3, OptiX denoiser) |
| `render_isaac.py` | The same replay in Isaac Sim 5.1 RTX (Replicator annotators, `rt_subframes` accumulation) |
| `modal_isaac.py` | Modal images, the volumes `zeroshot-isaac-data` (trajectories and frames) and `zeroshot-isaac-cache` (shader caches and `nvoptix.bin`), and the entry points |

Domain randomisation (`--dr`, 0 gives MuJoCo's own look and 1 is the default) varies:
- material colour tint and roughness,
- key-light direction, intensity, colour and softness,
- sky strength and rotation,
- which room is shown (30% of episodes).

MuJoCo's own per-episode variation (camera jitter, tints, room, sky rotation) is replayed underneath.

## Commands

Prerequisites: run from the repo root, with the contestant bundle checked out next to this repo
(`../reality-check-contestants`, or set `RC_ENGINE_DIR=<bundle>/engine`) and Modal authenticated for the
`zeroshot` workspace.

```sh
# Record 40 expert episodes on CPU, then path-trace them on 4 L40S GPUs.
modal run infra/isaac/modal_isaac.py::pipeline --task bolt_to_tray --seeds 100-139 \
    --traj traj/v1 --out render/v1 --gpus 4 --render-args "--spp 32"

# Options: --gpu L4|L40S|A10G   --noise 0.3 (perturbed expert)   --keep all   --skip-record
#          --render-args "--spp 64 --bounces 6 --dr 0.5 --full-res --max-episodes N --max-steps N"
#          --renderer isaac (Isaac Sim RTX; crashes inside Modal's gVisor sandbox, see below)

modal run infra/isaac/modal_isaac.py::check          # Isaac Sim / Vulkan smoke test on the GPU
```

Output: Modal volume **`zeroshot-isaac-data`**, path **`/render/<out>/`**. `render/v1` already holds 33 rendered
bolt_to_tray episodes (seeds 100-139, successes only): 5,249 steps, 15,747 camera frames, 63 MB. For example `render/v1/bolt_to_tray_s0_part00.npz`. With
`--full-res`, 640x360 JPEGs go under `render/<out>/full/<task>/<seed>/`.

## Consuming the data (training)

```sh
mkdir -p data && modal volume get zeroshot-isaac-data render/v1 data/   # -> data/v1/*.npz (a non-existent dest gets a zip)
python tools/train_bc.py --data data/v1 --out runs/isaac_v1                # same keys as the MuJoCo expert npz
# or inside Modal: mount the volume at /data and pass --data /data/render/v1
```

Checked: `train_bc.py` from `devin/1795870157-hidden-task-eval` loads `render/v1` (5,249 samples, 33 episodes) and trains
on it. On `dev`, `policy/net.py` uses `img.view(...)`, which fails on the non-contiguous augmented crop with any
data. PR #1 already changes it to `reshape`.

To mix the frames with MuJoCo data, put both sets of `.npz` files in one `--data` directory. Episode ids are the seeds,
so give the two sets disjoint seed ranges. The `goals`/`goal_eps` keys match the goal-conditioned loader on
`devin/1795870157-hidden-task-eval`.

## Measured throughput (640x360, 3 cameras, Cycles OptiX, 32 spp + OptiX denoiser, 4 bounces, DR on)

| GPU | camera frames/s | policy steps/s (3 views) | $/hour (GPU + 4 CPU + 16 GiB) | $ per 1k camera frames |
|---|---|---|---|---|
| L40S | 7.07 | 2.36 | 2.27 | 0.089 |
| L4 | 3.70 | 1.23 | 1.12 | 0.084 |
| RTX-PRO-6000 | 7.29 | 2.43 | 3.35 | 0.128 |

Prices are Modal list prices: L40S $0.000542/s, L4 $0.000222/s, RTX PRO 6000 $0.000842/s, CPU $0.0000131/core/s, memory
$0.00000222/GiB/s. Throughput covers render + PNG readback + JPEG/resize. The first launch per container adds
about 30 s for the USD import and the one-off `nvoptix.bin` fetch. Shards run in parallel with `--gpus N`.

## Isaac Sim on Modal: what works and what doesn't

- The Isaac Sim 5.1 pip install builds, and Vulkan sees the GPU once there is exactly one ICD (`VK_ICD_FILENAMES`).
- Kit's RTX renderer then segfaults in `librtx.scenedb.plugin` on the first frame. This happens on L40S, L4 and A10G, in both
  `PathTracing` and `RaytracedLighting`, with or without DLSS/multi-GPU/MDL flags and with `nvoptix.bin`
  supplied. The logs also show `"nvidia" kernel module is not loaded`, because gVisor has no `/proc/driver/nvidia`. Our reading is that
  Modal's gVisor GPU proxy does not support the Vulkan ray-tracing path Kit uses.
- Isaac Sim 4.5 needs Python 3.10, which Modal's current image builder rejects.
- `modal run infra/isaac/modal_isaac.py::matrix2` probed every RT-core GPU on Modal with both images: the pip install and NVIDIA's
  official `nvcr.io/nvidia/isaac-sim:5.1.0` container (with `NVIDIA_DRIVER_CAPABILITIES=all`). Every combination fails with the same
  `librtx.scenedb` segfault right after the extensions start, before the first frame:

  | image | T4 | L4 | A10G | L40S | RTX-PRO-6000 (Blackwell) |
  |---|---|---|---|---|---|
  | pip `isaacsim==5.1.0` | crash | crash | crash | crash | crash |
  | NGC `isaac-sim:5.1.0` | crash | not run | not run | crash | crash |

  All of these hosts run driver 620.70.06 under gVisor, so the GPU is not what matters.
- `render_isaac.py` is kept for any RTX host without that sandbox (a workstation or a cloud VM with an L4/L40S):
  `python render_isaac.py --traj ... --usd-root ... --out ... --mode pt|rt`. It is untested end to end for the
  reason above.
