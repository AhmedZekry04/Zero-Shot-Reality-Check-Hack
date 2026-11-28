"""The a4979fc held-out offline perception benchmark (no policy rollouts)."""
from pathlib import Path

from infra.modal_eval import app, artifacts

ROOT = Path("/eval-data/perception-v1")


@app.function(gpu=["L4", "A10G", "T4"], cpu=2, memory=4096, timeout=1800,
              volumes={"/eval-data": artifacts})
def render_views(task: str, cache: str):
    from tools.evaluate_perception import capture

    capture(task, 50200, 50263, ROOT / cache / task, native=True)
    artifacts.commit()


@app.function(cpu=2, memory=4096, timeout=1800, volumes={"/eval-data": artifacts})
def score_views(task: str, cache: str, checkpoint: str, baseline: str, bench: str, report: str):
    import json
    import shutil
    from tempfile import TemporaryDirectory

    import cv2
    import torch

    from tools.evaluate_perception import evaluate

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with TemporaryDirectory() as directory:
        weights = Path(directory)
        shutil.copyfile(ROOT / bench, weights / "bench_calibration.safetensors")
        results = {}
        for name, source in (("baseline", baseline), ("new", checkpoint)):
            for file in ("pose.safetensors", "pose.json"):
                shutil.copyfile(ROOT / source / "weights" / file, weights / file)
            results[name] = evaluate(ROOT / cache, weights, tasks=(task,))
        result = ROOT / cache / task / report
        result.write_text(json.dumps(results, allow_nan=False))
        artifacts.commit()


@app.local_entrypoint()
def benchmark(cache: str, checkpoint: str = "", baseline: str = "a4979fc-pilot-r2",
              bench: str = "a4979fc-pilot-r2/weights/bench_calibration.safetensors", report: str = "benchmark.json"):
    from infra.suite import MOCK, PUBLIC

    tasks = PUBLIC + MOCK
    if not checkpoint:
        list(render_views.map(tasks, kwargs={"cache": cache}))
    else:
        list(score_views.map(tasks, kwargs={"cache": cache, "checkpoint": checkpoint,
                                          "baseline": baseline, "bench": bench, "report": report}))
