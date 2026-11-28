"""The a4979fc held-out offline perception benchmark (no policy rollouts)."""
from pathlib import Path

from infra.modal_eval import app, artifacts

ROOT = Path("/eval-data/perception-v1")


def stage_checkpoint(weights, checkpoint, bench):
    import shutil

    shutil.copyfile(ROOT / bench, weights / "bench_calibration.safetensors")
    for file in ("pose.safetensors", "pose.json"):
        shutil.copyfile(ROOT / checkpoint / "weights" / file, weights / file)


@app.function(gpu=["L4", "A10G", "T4"], cpu=2, memory=4096, timeout=1800,
              volumes={"/eval-data": artifacts})
def render_views(task: str, cache: str):
    from tools.evaluate_perception import capture

    capture(task, 50200, 50263, ROOT / cache / task, native=True)
    artifacts.commit()


@app.function(gpu=["L4", "A10G", "T4"], cpu=2, memory=4096, timeout=1800,
              volumes={"/eval-data": artifacts})
def diagnose_views(task: str, cache: str, checkpoint: str, bench: str):
    import json
    from tempfile import TemporaryDirectory

    import cv2
    import torch

    from tools.diagnose_recall import diagnose

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    directory = ROOT / cache / task
    with TemporaryDirectory() as temporary:
        weights = Path(temporary)
        stage_checkpoint(weights, checkpoint, bench)
        result = diagnose(task, directory, weights)
    (directory / "recall-diagnosis.json").write_text(json.dumps(result, allow_nan=False))
    artifacts.commit()
    print(f"{task}: diagnosed {len(result)} scenes", flush=True)


@app.function(cpu=2, memory=4096, timeout=1800, volumes={"/eval-data": artifacts})
def score_views(task: str, cache: str, checkpoint: str, baseline: str, bench: str, report: str):
    import json
    from tempfile import TemporaryDirectory

    import cv2
    import torch

    from tools.evaluate_perception import checkpoint_report_name, evaluate

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with TemporaryDirectory() as directory:
        weights = Path(directory)
        results = {}
        for name, source in (("baseline", baseline), ("new", checkpoint)):
            stage_checkpoint(weights, source, bench)
            results[name] = evaluate(ROOT / cache, weights, tasks=(task,), expected_seeds=range(50200, 50264))
        result = ROOT / cache / task / checkpoint_report_name(report, weights)
        result.write_text(json.dumps(results, allow_nan=False))
        artifacts.commit()
        print(result.name, flush=True)


@app.local_entrypoint()
def benchmark(cache: str, checkpoint: str = "", baseline: str = "a4979fc-pilot-r2",
              bench: str = "a4979fc-pilot-r2/weights/bench_calibration.safetensors", report: str = "benchmark.json",
              diagnose: bool = False):
    from infra.suite import MOCK, PUBLIC

    tasks = PUBLIC + MOCK
    if diagnose:
        if not checkpoint:
            raise ValueError("recall diagnosis requires a checkpoint")
        list(diagnose_views.map(tasks, kwargs={"cache": cache, "checkpoint": checkpoint, "bench": bench}))
    elif not checkpoint:
        list(render_views.map(tasks, kwargs={"cache": cache}))
    else:
        list(score_views.map(tasks, kwargs={"cache": cache, "checkpoint": checkpoint,
                                          "baseline": baseline, "bench": bench, "report": report}))
