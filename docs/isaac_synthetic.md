# Isaac Sim RTX re-rendering for synthetic RGB data

Short note on whether to use Isaac Sim's RTX renderers (in particular *interactive path tracing*)
to generate extra training images for our Reality Check policy. The pipeline lives in
[`infra/isaac/`](../infra/isaac/README.md).

## The two RTX modes

| | RTX Real-Time (`RaytracedLighting`) | RTX Interactive Path Tracing (`PathTracing`) |
|---|---|---|
| Light transport | Rasterised primary visibility + ray-traced shadows/reflections/AO, approximated GI, DLSS/denoiser | Unbiased Monte-Carlo path tracing (multi-bounce GI, soft shadows, caustic-free glossy), progressive accumulation + OptiX denoiser |
| Cost per frame | ~1 sample, a few ms at 640x360 | `spp x subframes` samples; 10-100x real-time |
| Quality knobs | `/rtx/...` real-time settings, DLSS mode | `/rtx/pathtracing/spp`, `totalSpp`, `maxBounces`, denoiser; Replicator `rt_subframes` to accumulate before capture |
| Typical SDG use | Large-volume randomised datasets | Small/medium datasets where physically correct light matters (metal, gloss, inter-reflection) |

Both need RT cores: run on L4 / L40S / A10G (Ada / Ampere RTX), **not** H100/A100.

Docs:
- RTX renderer overview and modes: https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer.html
- Interactive path tracing settings: https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_pt.html
- Real-time mode settings: https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_rt.html
- Replicator `rt_subframes` (accumulate subframes per capture): https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/subframes_examples.html
- Isaac Sim headless / `SimulationApp` (`renderer` = `RaytracedLighting` | `PathTracing`): https://docs.isaacsim.omniverse.nvidia.com/latest/python_scripting/manual_standalone_python.html
- Isaac Sim pip install: https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html
- Isaac Sim system requirements (RTX GPU required): https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html
- Isaac Lab camera / tiled rendering: https://isaac-sim.github.io/IsaacLab/main/source/overview/core-concepts/sensors/camera.html
- Blender Cycles GPU rendering (OptiX): https://docs.blender.org/manual/en/latest/render/cycles/gpu_rendering.html
- Modal GPU guide / Blender example: https://modal.com/docs/guide/gpu , https://modal.com/docs/examples/blender_video

## Is it worth it here?

**For the judged sim score: mostly no.** The score is computed from MuJoCo's OpenGL renderer
(`rc_engine.tasks.tabletop`, 640x360, its own lights/textures/rooms and per-episode visual
randomisation). Training on path-traced images moves the training distribution *away* from the judged
one. The highest-value images for the sim score are MuJoCo's own, rendered at scale (cheap: CPU/EGL),
with MuJoCo-side randomisation.

**Where it does help:**
1. **Real-arm round (top 3).** The real cell has metallic fasteners, grey PLA, soft area lighting and
   inter-reflections that MuJoCo's rasteriser does not model. Mixing path-traced frames (with heavy
   lighting / material / background randomisation) into training is the standard way to make a
   visuomotor policy robust to the sim-to-real appearance gap.
2. **Domain randomisation breadth.** Isaac/Replicator makes it easy to randomise light count, colour
   temperature, HDR domes, roughness/metalness and textures beyond what the MJCF supports, which acts
   as a regulariser even for the MuJoCo-judged hidden tasks (new objects / backgrounds).
3. **Same labels for free.** Because we replay the MuJoCo expert's *states*, actions/proprio are
   unchanged; only pixels change. Any `.npz` from this pipeline drops straight into `tools/train_bc.py`.

**Recommendation.** Keep MuJoCo frames as the bulk of the data (the judged distribution); add Isaac
frames as a minority augmentation (e.g. 20-30%) once the MuJoCo-only policy works, and lean on them
for the real-arm checkpoint. Real-time RTX with randomisation is usually the better $/frame trade;
path tracing is worth it for a small "hi-fi" slice (metal fasteners, glossy fixture) or as a
validation set to measure appearance robustness.

## What we built and measured

The pipeline is in [`infra/isaac/`](../infra/isaac/README.md):
1. It replays the scripted expert's MuJoCo states.
2. It exports the cell (UR12e, 2F-140, fixture, fasteners, rooms, the three cameras) to USD.
3. It re-renders each step path-traced, with lighting, material, sky and room randomisation.
4. It writes `tools/train_bc.py`-format npz files to the Modal volume `zeroshot-isaac-data`.

**Isaac Sim's RTX renderer does not run on Modal.** Kit segfaults in `librtx.scenedb` on the first frame
on every RT-core GPU type Modal offers (T4 / L4 / A10G / L40S / RTX PRO 6000 Blackwell), in both path-tracing and real-time modes. This holds for both the pip install and NVIDIA's official NGC container. This looks like a limit
of Modal's gVisor GPU sandbox; the details are in the README. On Modal the
path tracer is therefore **Blender Cycles with OptiX** (also RT-core accelerated). It consumes the same USD
export and trajectories. `render_isaac.py` (RTX `PathTracing` / `RaytracedLighting` through Replicator) is kept for
an RTX host outside that sandbox.

Measured at 640x360, 32 spp + OptiX denoiser, DR on:

| GPU | camera frames/s | $ per 1k camera frames |
|---|---|---|
| L40S | 7.07 | 0.089 |
| L4 | 3.70 | 0.084 |
| RTX PRO 6000 | 7.29 | 0.128 |

At these rates, a 40-episode, ~6.5k-step dataset (~20k camera frames) costs about $1.8.

Rendering in real-time RTX mode (Isaac, where it runs) is typically 10x+ faster per frame than 32-spp path tracing.
On Modal, lowering `--spp` (e.g. 8 with the denoiser) is the equivalent speed/quality knob.
