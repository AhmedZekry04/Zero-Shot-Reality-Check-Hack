"""Gate 1 & Gate 2: Download FLUX 3 Action checkpoints, inspect license, and benchmark offline on RTX PRO 6000 in v13 image."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
BUNDLE = Path(os.environ.get("RC_BUNDLE", REPO.parent / "reality-check-contestants"))
release_path = BUNDLE / "runtime/release.json" if modal.is_local() else Path("/opt/rc-eval/release.json")
release = json.loads(release_path.read_text())["image"]
POLICY_IMAGE = f"{release['repository']}@{release['platform_digests']['linux/amd64']}"

image = None
if modal.is_local():
    image = (
        modal.Image.from_registry(POLICY_IMAGE)
        .dockerfile_commands("ENTRYPOINT []")
        .env({
            "NVIDIA_DRIVER_CAPABILITIES": "all",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "2",
        })
        .add_local_file(release_path, "/opt/rc-eval/release.json")
    )

app = modal.App("zeroshot-flux3-gate1", image=image)
cache_vol = modal.Volume.from_name("zeroshot-flux3-cache", create_if_missing=True)
CACHE_ROOT = Path("/flux3-cache")


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if path.is_file():
        return path.stat().st_size
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


@app.function(
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/flux3-cache": cache_vol},
    secrets=[modal.Secret.from_name("huggingface")],
    env={"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"},
)
def download_and_inspect() -> dict:
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    from huggingface_hub import HfApi, snapshot_download

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("No HF_TOKEN found in Modal secret 'huggingface'")
    api = HfApi(token=token)

    report: dict = {"repos": {}, "licenses": {}}
    for repo_id in ("black-forest-labs/flux-3-action-base", "black-forest-labs/flux-3-action-droid"):
        info = api.repo_info(repo_id=repo_id, files_metadata=True)
        files = []
        for s in info.siblings or []:
            files.append({"path": s.rfilename, "size_mb": round((s.size or 0) / 1e6, 2)})
        report["repos"][repo_id] = {
            "sha": info.sha,
            "gated": str(info.gated),
            "files": files,
        }
        print(f"\n=== {repo_id} (sha={info.sha}, gated={info.gated}) ===", flush=True)
        for f in files:
            print(f"  {f['size_mb']:8.2f} MB  {f['path']}", flush=True)

    # Download shared encoders from base (VAE + text_encoder + license/readme)
    base_dir = CACHE_ROOT / "flux-3-action-base"
    base_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    snapshot_download(
        repo_id="black-forest-labs/flux-3-action-base",
        local_dir=str(base_dir),
        allow_patterns=[
            "video_vae.safetensors",
            "text_encoder/*",
            "LICENSE*",
            "NOTICE*",
            "README.md",
            "config.json",
        ],
        token=token,
    )
    print(f"\nDownloaded base encoders in {time.monotonic() - t0:.1f}s", flush=True)

    # Download DROID root + BF16 variants (gd, sd) — skip fp8r
    droid_dir = CACHE_ROOT / "flux-3-action-droid"
    droid_dir.mkdir(parents=True, exist_ok=True)
    t1 = time.monotonic()
    snapshot_download(
        repo_id="black-forest-labs/flux-3-action-droid",
        local_dir=str(droid_dir),
        ignore_patterns=["*fp8*", "*FP8*"],
        token=token,
    )
    print(f"Downloaded droid (BF16 root + gd + sd) in {time.monotonic() - t1:.1f}s", flush=True)

    cache_vol.commit()

    # Collect license & notice texts
    for name, d in (("base", base_dir), ("droid", droid_dir)):
        for pat in ("LICENSE*", "NOTICE*"):
            for p in sorted(d.glob(pat)):
                if p.is_file():
                    text = p.read_text(errors="replace")
                    report["licenses"][f"{name}/{p.name}"] = text
                    print(f"\n=== {name}/{p.name} ({len(text)} chars) ===", flush=True)
                    print(text[:4000], flush=True)
        readme = d / "README.md"
        if readme.is_file():
            report["licenses"][f"{name}/README_head"] = readme.read_text(errors="replace")[:3000]

    # Measure sizes on disk
    vae_gb = _dir_size_bytes(base_dir / "video_vae.safetensors") / 1e9 if (base_dir / "video_vae.safetensors").exists() else 0.0
    te_gb = _dir_size_bytes(base_dir / "text_encoder") / 1e9 if (base_dir / "text_encoder").exists() else 0.0
    sizes = {
        "video_vae_gb": round(vae_gb, 3),
        "text_encoder_gb": round(te_gb, 3),
        "droid_root_files_gb": round(
            sum(p.stat().st_size for p in droid_dir.iterdir() if p.is_file()) / 1e9, 3
        ),
    }
    variants_dir = droid_dir / "variants"
    if variants_dir.is_dir():
        for sub in sorted(variants_dir.iterdir()):
            if sub.is_dir():
                sizes[f"droid_variant_{sub.name}_gb"] = round(_dir_size_bytes(sub) / 1e9, 3)
    report["sizes_gb"] = sizes
    print("\n=== SIZES (GB) ===", json.dumps(sizes, indent=2), flush=True)
    return report


def _vm_mem_gb() -> tuple[float, float]:
    """Return (VmRSS_gb, VmHWM_gb) from /proc/self/status."""
    rss_kb = hwm_kb = 0
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            rss_kb = int(line.split()[1])
        elif line.startswith("VmHWM:"):
            hwm_kb = int(line.split()[1])
    return rss_kb / 1e6, hwm_kb / 1e6


@app.function(
    gpu="RTX-PRO-6000",
    cpu=8,
    memory=65536,
    timeout=1800,
    block_network=True,
    volumes={"/flux3-cache": cache_vol},
)
def benchmark_variant(variant: str = "root", compile_model: bool = False, n_iters: int = 12) -> dict:
    """Offline benchmark of flux-3-action-droid (root, gd, or sd) inside v13 on RTX PRO 6000."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["F3_NATTEN_BACKEND"] = "flex-fna"
    os.environ["HOME"] = "/scratch/home"
    os.environ["TMPDIR"] = "/scratch/tmp"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/scratch/inductor"
    for p in ("/scratch/home", "/scratch/tmp", "/scratch/inductor"):
        Path(p).mkdir(parents=True, exist_ok=True)

    import natten
    import numpy as np
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.flux3.f3 import video_vae as _f3_vvae
    from lerobot.policies.flux3.modeling_flux3 import Flux3Policy

    # Eager flex-fna materializes a dense Q_LEN x KV_LEN mask (~9.4 TiB at 544x736 DROID canvas).
    # Enabling compiled flex-fna avoids dense mask allocation (video VAE is always frozen / forward-only).
    natten.allow_flex_compile(True)
    _orig_na2d = _f3_vvae.na2d
    _orig_na3d = _f3_vvae.na3d

    def _wrap_na(fn, name):
        seen = set()
        def _wrapped(*args, **kwargs):
            kwargs.setdefault("backend", "flex-fna")
            kwargs.setdefault("torch_compile", True)
            q = args[0] if args else kwargs.get("query")
            key = (name, tuple(q.shape), str(kwargs.get("kernel_size")), str(kwargs.get("is_causal")))
            t0 = time.monotonic()
            if key not in seen:
                print(f"[na] ENTER {key}", flush=True)
            out = fn(*args, **kwargs)
            if key not in seen:
                seen.add(key)
                torch.cuda.synchronize()
                print(f"[na] DONE  {key} in {time.monotonic() - t0:.2f}s", flush=True)
            return out
        return _wrapped

    _f3_vvae.na2d = _wrap_na(_orig_na2d, "na2d")
    _f3_vvae.na3d = _wrap_na(_orig_na3d, "na3d")

    base_dir = CACHE_ROOT / "flux-3-action-base"
    droid_dir = CACHE_ROOT / "flux-3-action-droid"
    model_dir = droid_dir if variant == "root" else droid_dir / "variants" / variant

    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in {model_dir}; contents: {list(model_dir.iterdir()) if model_dir.exists() else 'MISSING'}")

    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[bench] variant={variant} compile={compile_model} gpu={gpu_name} ({gpu_total_gb:.1f} GB)", flush=True)

    torch.cuda.reset_peak_memory_stats()
    t_start = time.monotonic()

    config = PreTrainedConfig.from_pretrained(str(model_dir), local_files_only=True)
    config.device = "cuda"
    config.video_vae_id = str(base_dir / "video_vae.safetensors")
    config.text_encoder_id = str(base_dir / "text_encoder")
    config.compile_model = compile_model
    config.dtype = torch.bfloat16
    if hasattr(config, "attn_mode"):
        config.attn_mode = "torch"

    print(
        f"[bench] config: sampler={config.sampler} steps={config.num_inference_steps} "
        f"guidance={config.guidance_scale}/{config.guidance_scale_action} "
        f"shift={config.sampler_shift} chunk={config.chunk_size} "
        f"n_obs={config.n_obs_steps} cond={config.conditioning} "
        f"layout={config.camera_layout} cam_keys={config.camera_keys}",
        flush=True,
    )

    policy = Flux3Policy.from_pretrained(str(model_dir), config=config, local_files_only=True)
    policy.to("cuda")
    policy.eval()

    # Single-frame inference optimization (matches BFL's encode_frame() / history conditioning):
    # avoid repeating T=1 to 45 frames (which creates 1.13M tokens in NATTEN3D and OOMs/stalls flex-fna).
    _vae = policy.frozen.video_vae
    _orig_vae_encode = _vae.encode

    def _fast_encode(video):
        if video.shape[2] == 1:
            return _vae.encode_task(video)
        return _orig_vae_encode(video)

    _vae.encode = _fast_encode

    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        pretrained_path=str(model_dir),
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )
    torch.cuda.synchronize()
    load_s = time.monotonic() - t_start
    print(f"[bench] loaded in {load_s:.2f}s (gpu_alloc={torch.cuda.memory_allocated()/1e9:.2f}GB)", flush=True)

    # Build realistic 3x (360, 640) observation matching checkpoint features
    features = policy.config.input_features
    image_keys = sorted(k for k in features if k.startswith("observation.images."))
    state_dim = int(features["observation.state"].shape[-1])
    rng = np.random.default_rng(42)

    def make_batch(prompt: str) -> dict:
        b: dict = {
            "observation.state": torch.zeros(state_dim, dtype=torch.float32),
            "task": prompt,
        }
        for k in image_keys:
            arr = rng.integers(0, 255, size=(3, 360, 640), dtype=np.uint8)
            b[k] = torch.from_numpy(arr).float() / 255.0
        return b

    # 3 untimed warmup calls (matches judged runner)
    t_warm = time.monotonic()
    policy.reset()
    for i in range(3):
        with torch.inference_mode():
            batch = preprocess(make_batch("Pick up the bolt and place it in the tray."))
            chunk = policy.predict_action_chunk(batch)
            chunk = postprocess(chunk)
        torch.cuda.synchronize()
    warmup_s = time.monotonic() - t_warm
    ready_s = load_s + warmup_s

    # Timed calls (same prompt — tests cached text encoder as in a real episode)
    latencies_ms: list[float] = []
    finite_ok = True
    chunk_shape = None
    for i in range(n_iters):
        raw_batch = make_batch("Pick up the bolt and place it in the tray.")
        torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.inference_mode():
            batch = preprocess(raw_batch)
            chunk = policy.predict_action_chunk(batch)
            chunk = postprocess(chunk)
        torch.cuda.synchronize()
        dt_ms = (time.monotonic() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        t_chunk = chunk["action"] if isinstance(chunk, dict) else chunk
        t_chunk = torch.as_tensor(t_chunk)
        chunk_shape = list(t_chunk.shape)
        if not torch.isfinite(t_chunk).all().item():
            finite_ok = False

    # Also time 1 call with a brand new prompt (measures text-encoder miss overhead)
    raw_new = make_batch("Insert the smaller bolt into the hole that matches its size.")
    torch.cuda.synchronize()
    t0 = time.monotonic()
    with torch.inference_mode():
        batch = preprocess(raw_new)
        chunk = policy.predict_action_chunk(batch)
        chunk = postprocess(chunk)
    torch.cuda.synchronize()
    new_prompt_ms = (time.monotonic() - t0) * 1000.0

    gpu_alloc_peak_gb = torch.cuda.max_memory_allocated() / 1e9
    gpu_resv_peak_gb = torch.cuda.max_memory_reserved() / 1e9
    cpu_rss_gb, cpu_hwm_gb = _vm_mem_gb()

    arr_ms = np.array(latencies_ms)
    res = {
        "variant": variant,
        "compile_model": compile_model,
        "gpu": gpu_name,
        "sampler": config.sampler,
        "num_inference_steps": config.num_inference_steps,
        "guidance_scale": config.guidance_scale,
        "guidance_scale_action": config.guidance_scale_action,
        "chunk_size": config.chunk_size,
        "load_s": round(load_s, 2),
        "warmup_3calls_s": round(warmup_s, 2),
        "ready_s": round(ready_s, 2),
        "p50_ms": round(float(np.percentile(arr_ms, 50)), 1),
        "p95_ms": round(float(np.percentile(arr_ms, 95)), 1),
        "mean_ms": round(float(arr_ms.mean()), 1),
        "new_prompt_ms": round(new_prompt_ms, 1),
        "gpu_alloc_peak_gb": round(gpu_alloc_peak_gb, 2),
        "gpu_reserved_peak_gb": round(gpu_resv_peak_gb, 2),
        "cpu_rss_gb": round(cpu_rss_gb, 2),
        "cpu_hwm_gb": round(cpu_hwm_gb, 2),
        "combined_peak_gb": round(cpu_hwm_gb + gpu_resv_peak_gb, 2),
        "chunk_shape": chunk_shape,
        "finite": finite_ok,
        "cum_act_75calls_exec16_s": round(75 * float(np.percentile(arr_ms, 95)) / 1000.0, 2),
        "cum_act_150calls_exec8_s": round(150 * float(np.percentile(arr_ms, 95)) / 1000.0, 2),
        "est_6x_ready_s": round(6 * ready_s, 1),
    }
    print("\n=== BENCHMARK RESULT ===", json.dumps(res, indent=2), flush=True)
    return res


@app.local_entrypoint()
def main(mode: str = "all", compile_model: bool = False, variant: str = "all"):
    if mode in ("download", "all"):
        dl = download_and_inspect.remote()
        out = Path("/tmp/flux3_gate1_download.json")
        out.write_text(json.dumps(dl, indent=2))
        print(f"Saved download/license report to {out}")
    if mode in ("bench", "all"):
        variants = ("root", "gd", "sd") if variant == "all" else tuple(variant.split(","))
        results = list(benchmark_variant.starmap([(v, compile_model) for v in variants]))
        out = Path("/tmp/flux3_gate1_bench.json")
        out.write_text(json.dumps(results, indent=2))
        print("\n=== ALL BENCH RESULTS ===")
        print(json.dumps(results, indent=2))
