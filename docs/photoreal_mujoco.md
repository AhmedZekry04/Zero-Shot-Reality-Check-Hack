# MuJoCo photoreal replay

![Judged and Filament renders at the same state, wrist/left/right from top to bottom](photoreal_mujoco_comparison.jpg)

This is an **offline appearance variant**, not a replacement evaluation engine. The judged simulation runs
the expert. Replay restores its MuJoCo integration state (including arm and gripper joints, all free-body
poses, and the mocap fixture pose) into a copy of the reset model. It does not integrate the actions or
infer object pose from proprioception. The meshes, camera parameters, masses, collision geometry, and
contact settings are untouched.

[MuJoCo 4.0.1](https://mujoco.readthedocs.io/en/4.0.1/programming/rendering.html) provides the native Filament
renderer in `mujoco-studio`, installed by `mujoco==4.0.1`. It is a physically based raster renderer, not a path
tracer. It uses the same scene and calibrated table/environment textures as the participant bundle, with
metallic-roughness surfaces, image-based lighting, soft shadows, and 4× MSAA.

## Assets and attribution

[SimReady Hardware](https://huggingface.co/datasets/projectsim/simready-hardware) by projectsim is
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We use the matching visual meshes already
converted and decimated by Reality Check (revision `827f45cdffe63ae699351fdba58c50de73e4d40a`):

| Standard | Matches |
| --- | --- |
| ISO 4017 bolt | M16×50, M24×70, M30×100 |
| ISO 4032 nut | M24, M30, M36 |
| DIN 125-A washer | M33 |
| Tray / hole / hex-pocket fixture | No SimReady match; original contest mesh and inlay, matte polymer finish |

The fastener packages supply USD metallic-roughness shader values, not image texture maps. The downloader
fetches only four small shader definitions; it does not load the dataset's mass, friction, or USD physics.
The workshop, office, and bay visuals are inherited through the participant bundle, including its existing
SimReady-derived room textures. See the bundle's `assets/fasteners/VENDORED.md` for mesh conversion details.

## Generate data

From the team repo root, using Python 3.11 or 3.12 with EGL/Mesa installed. The verification used contestant
bundle commit `8eda78fe605407ff01de3f8d2ab461b2601a3c72`; keep that revision and camera configuration constant
between recording and rendering. With no GPU, use `--device cpu`; if there is no X display, put
`xvfb-run -a` before the `render` command. The Linux GPU path uses headless Vulkan.

```sh
uv pip install --python .venv/bin/python 'mujoco==4.0.1' 'numpy==2.4.6' 'pillow==13.0.0' 'huggingface-hub==2.4.0'
export RC_CONTESTANTS="$HOME/repos/reality-check-contestants"
export PYTHONPATH="$RC_CONTESTANTS/engine" MUJOCO_GL=egl
WORK="$HOME/data/photoreal-mujoco"
.venv/bin/python -m sim_photoreal.replay assets --assets "$WORK/simready"
.venv/bin/python -m sim_photoreal.replay record --task bolt_to_tray --seeds 1-1 --out "$WORK/states"
.venv/bin/python -m sim_photoreal.replay render "$WORK"/states/*.npz --assets "$WORK/simready" --out "$WORK/bc" --device cpu
```

`record` keeps successful episodes by default. `--max-steps 24 --keep-all` is a useful benchmark or preview
with seed 0, but do not imitate failed rollouts. Each training row concatenates wrist, left, right RGB channels
from 640×360 renders, JPEG 90 and bilinear resized to 96×54 exactly as the expert does. The `imgs`, `props`,
`acts`, `eps`, and `instr` keys work with `tools/train_bc.py`. Add `--goal-views` for the goal-conditioned trainer
on PR #1: this adds `goals` and `goal_eps` for the same per-episode render style. The base trainer's
`--drop` assumes all arrays are per-step, so use shards without the optional goal keys when using that flag
on the base trainer. `--finish` chooses a fixed finish; `--randomize 42` samples finishes, roughness, fixture/table
tint, and illumination once per episode without changing the cameras or physics.

On Modal in the team’s `zeroshot` profile, with the existing `huggingface` secret:

```sh
.venv/bin/python -m modal run --profile zeroshot sim_photoreal/modal_render.py \
  --task bolt_to_tray --seeds 1-1 --run tray-photo-01 --device gpu --randomize 42
```

Omit `--profile zeroshot` when using workspace-scoped Modal environment credentials. The private
`zeroshot-photoreal-mujoco` volume stores states and BC shards under the run name. Keep both off git.
The local three-way comparison uses the LeRobot v3 footage from
[w3joe/reality-check-dataset](https://huggingface.co/datasets/w3joe/reality-check-dataset), with no stated
redistribution licence and people visible, so only the two simulated columns are checked in. Reproduce the
third column locally with `ffmpeg` and a local checkout of the dataset:

```sh
.venv/bin/python -m sim_photoreal.replay record --task bolt_to_tray --seeds 0-0 \
  --max-steps 24 --keep-all --out "$WORK/preview"
.venv/bin/python -m sim_photoreal.replay render "$WORK/preview/bolt_to_tray-0.npz" \
  --assets "$WORK/simready" --out "$WORK/preview-bc" --step 12 --comparison "$WORK/with-real.jpg" \
  --real-root "$HOME/data/reality-check-dataset" --real-file 0 --real-time 0
```

## Throughput and training mix

Measured on `bolt_to_tray` seed 0, 24 steps × 3 cameras at 640×360. FPS counts individual RGB frames and
includes native rendering and readback; it excludes scene loading, expert capture, goal renders, JPEG encoding,
and disk.

| Backend | Time for 72 frames | Frames/s | Estimated Modal $/1k frames (render only) |
| --- | ---: | ---: | ---: |
| Local OpenGL llvmpipe, 8-vCPU Xeon VM | 11.38 s | 6.33 | — |
| Modal OpenGL llvmpipe, 4 vCPU / 8 GiB | 18.63 s | 3.86 | $0.0182 |
| Modal Vulkan NVIDIA L4, 4 vCPU / 8 GiB | 1.68 s | 42.96 | $0.0068 |

Estimates use [Modal's published prices](https://modal.com/pricing) ($0.0000131/vCPU-s,
$0.00000222/GiB-s, $0.000222/L4-s). The tiny Modal jobs took 29.08 s (CPU) and 11.10 s (GPU)
inside the worker, including capture, asset fetch, scene initialization, JPEGs, and volume commit; larger
batches are needed for an end-to-end cost estimate. A full 156-step successful rollout also rendered with
appearance randomization on the local CPU (468 frames, 4.42 frames/s).

Train a grey-only baseline first. Then try **80–90% judged-style frames and 10–20% Filament/randomized
frames** with whole episodes from the same task distribution. Split by the underlying task/seed before mixing
variants to avoid putting two renders of the same trajectory in training and validation. Compare on held-out
judged grey PLA first and keep a separate real-camera validation set if available. Keep a nylon/grey
variant in the mix if metal finishes hurt judged performance.
