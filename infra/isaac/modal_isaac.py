"""Isaac Sim (RTX path tracing) on Modal: image, volumes and entry points for synthetic re-rendering.

    modal run infra/isaac/modal_isaac.py::check            # GPU/Vulkan/Isaac smoke test, renders one test frame

See infra/isaac/README.md for the full pipeline. Not part of the policy: judging never runs this file.
"""
from __future__ import annotations

import os
import pathlib

import modal

HERE = pathlib.Path(__file__).resolve().parent
ISAAC_VERSION = os.environ.get("ISAAC_VERSION", "5.1.0")  # 4.5.x needs Python 3.10, 5.x Python 3.11
PY = "3.10" if ISAAC_VERSION.startswith("4.") else "3.11"
GPU = "L40S"  # needs RT cores (L4 / L40S / A10G); H100 / A100 have none

NVIDIA_ICD = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0"}}'
NVIDIA_EGL = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}'

isaac_image = (
    modal.Image.debian_slim(python_version=PY)
    .apt_install(
        "libglu1-mesa", "libxt6", "libxrandr2", "libxinerama1", "libxcursor1", "libxi6", "libsm6", "libice6",
        "libegl1", "libgl1", "libglx0", "libvulkan1", "vulkan-tools", "libgomp1", "libxkbcommon0",
        "libxext6", "libx11-6", "libglib2.0-0", "libnss3", "libdbus-1-3", "pciutils", "wget",
    )
    .run_commands(
        "mkdir -p /usr/share/vulkan/icd.d /usr/share/glvnd/egl_vendor.d /etc/vulkan/icd.d",
        f"echo '{NVIDIA_ICD}' > /usr/share/vulkan/icd.d/nvidia_icd.json",
        f"echo '{NVIDIA_EGL}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json",
    )
    .pip_install(f"isaacsim[all,extscache]=={ISAAC_VERSION}", extra_index_url="https://pypi.nvidia.com")
    .pip_install("pillow", "numpy<2")
    .env({
        "OMNI_KIT_ACCEPT_EULA": "YES", "ACCEPT_EULA": "Y", "PRIVACY_CONSENT": "Y",
        "NVIDIA_DRIVER_CAPABILITIES": "all", "NVIDIA_VISIBLE_DEVICES": "all",
        # exactly one Vulkan ICD: duplicates (or llvmpipe) make Kit see the GPU twice and crash in rtx.scenedb
        "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/nvidia_icd.json", "VK_DRIVER_FILES": "/usr/share/vulkan/icd.d/nvidia_icd.json",
    })
)

app = modal.App("zeroshot-isaac")
cache = modal.Volume.from_name("zeroshot-isaac-cache", create_if_missing=True)
CACHE_MOUNTS = {"/cache": cache}


def _link_caches():
    """Persist Kit/Omniverse shader and texture caches across containers (first launch compiles shaders)."""
    import os

    for src, dst in (("/root/.cache/ov", "/cache/ov"), ("/root/.local/share/ov", "/cache/ov-data"),
                     ("/root/.nv", "/cache/nv")):
        os.makedirs(dst, exist_ok=True)
        os.makedirs(os.path.dirname(src), exist_ok=True)
        if not os.path.islink(src):
            if os.path.isdir(src):
                os.system(f"cp -rn {src}/. {dst}/ && rm -rf {src}")
            os.symlink(dst, src)


def _driver_fixups() -> str:
    """Make the host driver usable by Kit's RTX renderer inside Modal's container.

    Modal mounts the driver's .so files but not /usr/share/nvidia/nvoptix.bin, which OptiX (used by RTX
    path tracing and the denoisers) needs and which must match the host driver version. Fetch it once per
    driver version from NVIDIA's public driver .run into the cache volume. Also drop Mesa's
    device_select implicit Vulkan layer, which interferes with GPU enumeration.
    """
    import os
    import shutil
    import subprocess

    for f in ("/usr/share/vulkan/implicit_layer.d/VkLayer_MESA_device_select.json",):
        if os.path.exists(f):
            os.remove(f)
    ver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().splitlines()[0]
    dst = "/usr/share/nvidia/nvoptix.bin"
    if os.path.exists(dst):
        return ver
    cached = f"/cache/nvidia/{ver}/nvoptix.bin"
    if not os.path.exists(cached):
        os.makedirs(os.path.dirname(cached), exist_ok=True)
        run = f"/tmp/NVIDIA-{ver}.run"
        url = f"https://us.download.nvidia.com/XFree86/Linux-x86_64/{ver}/NVIDIA-Linux-x86_64-{ver}.run"
        subprocess.run(["wget", "-q", "-O", run, url], check=True)
        subprocess.run(["sh", run, "-x", "--target", "/tmp/nvdrv"], check=True, capture_output=True)
        shutil.copy("/tmp/nvdrv/nvoptix.bin", cached)
        shutil.rmtree("/tmp/nvdrv", ignore_errors=True)
        os.remove(run)
        cache.commit()
    os.makedirs("/usr/share/nvidia", exist_ok=True)
    shutil.copy(cached, dst)
    return ver


@app.function(image=isaac_image, gpu=GPU, volumes=CACHE_MOUNTS, timeout=3600)
def probe(launch: bool = True, renderer: str = "PathTracing", extra: str = "") -> dict:
    import glob
    import subprocess

    out = {}
    out["nvidia-smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    out["nvidia libs"] = sorted({p.split("/")[-1] for pat in ("libGLX_nvidia*", "libEGL_nvidia*", "libnvidia-gl*",
                                                              "libnvidia-rtcore*", "libnvoptix*")
                                 for d in ("/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/nvidia/lib64")
                                 for p in glob.glob(f"{d}/{pat}")})
    vk = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True)
    out["vulkaninfo"] = (vk.stdout + vk.stderr)[-1500:]
    if launch:
        _link_caches()
        out["driver fixups"] = _driver_fixups()
        env = dict(__import__("os").environ, PROBE_RENDERER=renderer, PROBE_EXTRA=extra)
        r = subprocess.run(["python", "-c", PROBE_SCRIPT], capture_output=True, text=True, timeout=3000, env=env)
        log = r.stdout + r.stderr
        open("/cache/probe_isaac.log", "w").write(log)
        keys = ("launched", "frame", "OK total", "Error]", "[Fatal]", "Traceback", "Exception")
        out["isaac"] = "\n".join([ln[:300] for ln in log.splitlines() if any(k in ln for k in keys)][:40])
        for f in glob.glob("/usr/local/lib/python3.1*/site-packages/isaacsim/kit/data/Kit/*/*/*.py.txt")[-1:]:
            out["py-spy"] = open(f).read()[-3000:]
        cache.commit()
    return out


PROBE_SCRIPT = r"""
import time
t0 = time.time()
from isaacsim import SimulationApp
import os
app = SimulationApp({"headless": True, "renderer": os.environ.get("PROBE_RENDERER", "PathTracing"), "width": 640,
                     "height": 360, "extra_args": os.environ.get("PROBE_EXTRA", "").split()})
print("launched", round(time.time() - t0, 1), flush=True)
import omni.replicator.core as rep
import numpy as np
from pxr import UsdGeom, UsdLux
import omni.usd
stage = omni.usd.get_context().get_stage()
UsdGeom.Cube.Define(stage, "/World/cube").GetSizeAttr().Set(0.2)
UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(1000)
cam = rep.create.camera(position=(1, 1, 1), look_at=(0, 0, 0))
rp = rep.create.render_product(cam, (640, 360))
ann = rep.AnnotatorRegistry.get_annotator("rgb")
ann.attach([rp])
import carb
s = carb.settings.get_settings()
s.set("/rtx/rendermode", os.environ.get("PROBE_RENDERER", "PathTracing"))
s.set("/rtx/pathtracing/spp", 16)
s.set("/rtx/pathtracing/totalSpp", 16)
for i in range(3):
    t = time.time(); rep.orchestrator.step(rt_subframes=4); a = ann.get_data()
    print("frame", i, a.shape, a.dtype, float(a[..., :3].mean()), round(time.time() - t, 2), flush=True)
from PIL import Image
Image.fromarray(a[..., :3]).save("/cache/probe.png")
print("OK total", round(time.time() - t0, 1))
app.close()
"""


# ------------------------------------------------------------------------------------------ pipeline
# The engine (rc_engine + MJCF/meshes) comes from the contestant bundle checkout next to this repo.
REPO = HERE.parents[1] if len(HERE.parents) > 1 else HERE  # inside the container the module sits at /root
ENGINE = pathlib.Path(os.environ.get("RC_ENGINE_DIR", REPO.parent / "reality-check-contestants" / "engine"))
data = modal.Volume.from_name("zeroshot-isaac-data", create_if_missing=True)

record_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0", "usd-core==26.11")
    .env({"PYTHONPATH": "/engine:/repo/tools:/repo/infra/isaac", "PYTHONUNBUFFERED": "1"})
)
if modal.is_local():
    record_image = (record_image
                    .add_local_dir(ENGINE / "rc_engine", "/engine/rc_engine", ignore=["**/__pycache__"])
                    .add_local_dir(REPO / "tools", "/repo/tools", ignore=["**/__pycache__"])
                    .add_local_dir(HERE, "/repo/infra/isaac", ignore=["**/__pycache__"]))
isaac_run_image = isaac_image.add_local_dir(HERE, "/repo/infra/isaac", ignore=["**/__pycache__"]) if modal.is_local() else isaac_image


@app.function(image=record_image, cpu=2, memory=4096, volumes={"/data": data}, timeout=3600)
def record(task: str, seeds: str, traj: str, noise: float = 0.0, keep: str = "success") -> str:
    import subprocess

    cmd = ["python", "/repo/infra/isaac/record_states.py", "--task", task, "--seeds", seeds,
           "--out", f"/data/{traj}", "--noise", str(noise), "--keep", keep]
    r = subprocess.run(cmd, capture_output=True, text=True)
    data.commit()
    tail = (r.stdout + r.stderr).strip().splitlines()
    return tail[-1] if r.returncode == 0 else "FAILED " + "\n".join(tail[-15:])


@app.function(image=isaac_run_image, gpu=GPU, volumes={"/data": data, **CACHE_MOUNTS}, timeout=6 * 3600)
def render(traj: str, task: str, out: str, shard: str = "0/1", args: str = "") -> str:
    import shlex
    import subprocess

    _link_caches()
    _driver_fixups()
    data.reload()
    cmd = ["python", "/repo/infra/isaac/render_isaac.py", "--traj", f"/data/{traj}/{task}",
           "--usd-root", f"/data/{traj}/usd", "--out", f"/data/{out}", "--shard", shard, *shlex.split(args)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        if not line.startswith(("[Info]", "[Warning]", "  ")) or "STATS" in line:
            print(line, end="", flush=True)
        lines.append(line)
    p.wait()
    data.commit()
    cache.commit()
    stats = [ln for ln in lines if ln.startswith("STATS")]
    return stats[-1].strip() if stats else "FAILED rc=%d\n%s" % (p.returncode, "".join(lines[-40:]))


# Blender Cycles (OptiX path tracing): Modal's gVisor GPU sandbox crashes Kit's Vulkan RTX renderer (see
# README), so this is the path-traced renderer that runs here. CUDA/OptiX work fine under gVisor.
cycles_image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("libxrender1", "libxxf86vm1", "libxfixes3", "libxi6", "libxkbcommon0", "libsm6", "libgl1",
                 "libegl1", "libxext6", "libx11-6", "libgomp1", "wget")
    .pip_install("bpy==5.3.0", "numpy==2.4.6", "pillow==13.0.0")
    .env({"PYTHONUNBUFFERED": "1", "NVIDIA_DRIVER_CAPABILITIES": "all"})
)
if modal.is_local():
    cycles_image = cycles_image.add_local_dir(HERE, "/repo/infra/isaac", ignore=["**/__pycache__"])


@app.function(image=cycles_image, gpu=GPU, cpu=4, memory=16384, volumes={"/data": data, **CACHE_MOUNTS},
              timeout=6 * 3600)
def render_cycles(traj: str, task: str, out: str, shard: str = "0/1", args: str = "") -> str:
    import shlex
    import subprocess

    _driver_fixups()
    data.reload()
    cmd = ["python", "/repo/infra/isaac/render_cycles.py", "--traj", f"/data/{traj}/{task}",
           "--usd-root", f"/data/{traj}/usd", "--out", f"/data/{out}", "--shard", shard, *shlex.split(args)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        if not any(k in line for k in ("| Saved:", "Fra:", "WARNING", "Warning:")):
            print(line, end="", flush=True)
        lines.append(line)
    p.wait()
    data.commit()
    stats = [ln for ln in lines if ln.startswith("STATS")]
    return stats[-1].strip() if stats else "FAILED rc=%d\n%s" % (p.returncode, "".join(lines[-40:]))


def _chunks(seeds: str, n: int) -> list[str]:
    a, b = (int(x) for x in seeds.split("-"))
    step = max(1, -(-(b - a + 1) // n))
    return [f"{s}-{min(b, s + step - 1)}" for s in range(a, b + 1, step)]


@app.local_entrypoint()
def pipeline(task: str = "bolt_to_tray", seeds: str = "100-139", traj: str = "traj/v1", out: str = "render/v1",
             noise: float = 0.0, keep: str = "success", record_workers: int = 8, gpus: int = 1,
             render_args: str = "", skip_record: bool = False, renderer: str = "cycles", gpu: str = GPU):
    """Record expert states on CPU, then re-render them path-traced on `gpus` RTX GPUs (renderer: cycles|isaac)."""
    if not skip_record:
        for line in record.starmap([(task, c, traj, noise, keep) for c in _chunks(seeds, record_workers)]):
            print("record:", line)
    fn = (render_cycles if renderer == "cycles" else render).with_options(gpu=gpu)
    for line in fn.starmap([(traj, task, out, f"{i}/{gpus}", render_args) for i in range(gpus)]):
        print("render:", line)
    print(f"done: frames in volume zeroshot-isaac-data at /{out}/{task}_s*_part*.npz")


@app.local_entrypoint()
def check(launch: bool = True):
    """GPU / Vulkan / Isaac Sim smoke test: prints driver, Vulkan devices and a path-traced test render."""
    for k, v in probe.remote(launch).items():
        print(f"== {k}\n{v}")


@app.function(image=isaac_image, cpu=2, volumes=CACHE_MOUNTS, timeout=600)
def sh(cmd: str) -> str:
    import subprocess

    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-12000:]


@app.local_entrypoint()
def run_sh(cmd: str, gpu: str = ""):
    """Debug helper: run a shell command inside the Isaac image (optionally on a GPU)."""
    print((sh.with_options(gpu=gpu) if gpu else sh).remote(cmd))


NO_DEBUG = ("--/ngx/enabled=false --/rtx-transient/dlssg/enabled=false --/renderer/multiGpu/enabled=false "
            "--/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 "
            "--/usd/enableOmniUsdMdlDiscoverOnStartup=false --/iray/verifyDriverVersion/enabled=false "
            "--/rtx/verifyDriverVersion/enabled=false")


@app.local_entrypoint()
def matrix():
    """Try GPU / renderer / flag combinations in parallel; prints the Isaac result lines of each."""
    combos = [("L40S", "PathTracing", NO_DEBUG), ("L40S", "RaytracedLighting", NO_DEBUG)]
    calls = [(c, probe.with_options(gpu=c[0]).spawn(True, c[1], c[2])) for c in combos]
    for c, call in calls:
        try:
            res = call.get()
            lines = [ln for ln in res.get("isaac", "").splitlines() if "Fatal]" not in ln or "Crash detected" in ln]
            print(f"===== {c[0]} {c[1]} extra={bool(c[2])}\n" + "\n".join(lines[:15]))
        except Exception as e:  # noqa: BLE001
            print(f"===== {c} EXC {e!r}")
