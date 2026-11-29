"""Warm evaluation pool. `modal deploy infra/warm_e2e.py` keeps GPU containers up with the judged image and engine
loaded. Clients (infra/warm_run.py) store the policy code under test once as a tarball in a modal.Dict (keyed by its
digest) and call `Runner.rep`. Runs then start at once: no image build, no cold start, no app-creation queue.

Every repetition runs exactly the claude_e2e harness logic (`claude_e2e._run_rep`) on the shipped code, extracted at
/alt (arm switch RC_CODE=alt), with the shipped infra/mock_tasks when present.
Sizing: RC_WARM_MIN warm containers (default 16), RC_WARM_MAX (default 32), RC_WARM_GPUS (default L4,A10G,L40S: no T4s,
which are left for a teammate).
"""
import os
import pathlib
import sys

import modal

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), "/submission/infra"]
import claude_e2e as base  # noqa: E402  same image, volume and repetition logic

app = modal.App(os.environ.get("RC_WARM_APP", "zs-warm"), image=base.image)  # a second pool: RC_WARM_APP=zs-warm2
code_store = modal.Dict.from_name("zs-warm-code", create_if_missing=True)
GPUS = os.environ.get("RC_WARM_GPUS", "L4,A10G,L40S").split(",")


_CPU = GPUS == ["cpu"]  # RC_WARM_GPUS=cpu: CPU runners (not under the workspace GPU cap; steps identical to GPU)


@app.cls(gpu=None if _CPU else GPUS, cpu=8.0 if _CPU else None, memory=16000 if _CPU else None,
         volumes={"/artifacts": base.artifacts}, timeout=3600,
         min_containers=int(os.environ.get("RC_WARM_MIN", "16")),
         max_containers=int(os.environ.get("RC_WARM_MAX", "32")), scaledown_window=900)
class Runner:
    @modal.method()
    def rep(self, digest: str, task: str, seed: int, entry: str, weights: str, max_steps: int = 1200,
            env: str = "") -> dict:
        import io
        import shutil
        import tarfile

        if getattr(self, "_digest", None) != digest:  # a new code version: unpack it once per container
            data = code_store[digest]
            shutil.rmtree("/alt", ignore_errors=True)
            os.makedirs("/alt")
            tarfile.open(fileobj=io.BytesIO(data), mode="r:gz").extractall("/alt")
            self._digest = digest
        spec = ",".join(x for x in (env, "RC_CODE=alt") if x)
        out = base._run_rep(task, seed, entry, weights, max_steps, spec)
        out["env"], out["code"] = env, digest[:10]  # the arm as the client named it, and the code version
        return out


@app.function(volumes={"/artifacts": base.artifacts}, timeout=5 * 3600)
def orchestrate(name: str, jobs: list) -> int:
    """Cloud-side sweep (no laptop needed): run `jobs` on the warm runners and keep /artifacts/results/<name>.json
    up to date (every 10 reps and at the end). Launched by `warm_run.py --detach NAME`; fetch with
    `modal volume get zeroshot-eval-artifacts results/NAME.json .`"""
    import json
    import os

    os.makedirs("/artifacts/results", exist_ok=True)
    path, rows = f"/artifacts/results/{name}.json", []
    for i, r in enumerate(Runner().rep.starmap(jobs, return_exceptions=True, order_outputs=False), 1):
        rows.append(r if isinstance(r, dict) else {"task": "?", "end_reason": "infra_error", "error": repr(r)[:300]})
        if i % 10 == 0 or i == len(jobs):
            with open(path, "w") as f:
                json.dump(rows, f)
            base.artifacts.commit()
    return len(rows)
