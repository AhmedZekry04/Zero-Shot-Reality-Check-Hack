"""Ground-truth ceiling of the privileged scripted expert, on the same engine/seeds/tasks as infra/claude_e2e.py.

The expert (expert_ref/skills_036a9ad.py = origin/dev policy/skills.py @ 5b336ec, i.e. the 036a9ad expert) drives
the engine env directly with privileged access. Same image, engine pack (a4979fc), task pack (infra/mock_tasks)
and default stop mode as claude_e2e (safety box / J1/J3 / flange-speed stops always on). Evaluation only.

Every attribute the expert reads from the env during an episode is logged (count, first/last control step,
distinct steps, part names passed), so the report can say exactly which simulator quantities it depends on.

    modal run infra/expert_ceiling.py --tasks h_nut_pocket,... --seeds 9000-9015 --out out.json
"""
from __future__ import annotations

import json
import pathlib

import modal

REPO = pathlib.Path(__file__).resolve().parents[1]
ENGINE = pathlib.Path("/home/user/reality-check/reality-check-practice/engine")  # pack a4979fc
POLICY_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"

image = (
    modal.Image.from_registry(POLICY_IMAGE)
    .dockerfile_commands("ENTRYPOINT []")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "MUJOCO_GL": "egl",
          "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "2",
          "PYTHONPATH": "/submission:/opt/rc-eval"})
    .add_local_dir(ENGINE / "rc_engine", "/opt/rc-eval/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(REPO, "/submission", ignore=[".git", "**/__pycache__", "weights", "*.zip", ".venv"])
)
app = modal.App("exp-ceiling", image=image)


class EnvSpy:
    """Transparent proxy over the engine env that logs every attribute the expert reads."""

    def __init__(self, env):
        object.__setattr__(self, "_e", env)
        object.__setattr__(self, "_log", {})

    def _note(self, name, arg=None):
        e = object.__getattribute__(self, "_e")
        rec = object.__getattribute__(self, "_log").setdefault(name, {"n": 0, "first": None, "last": None,
                                                                         "steps": set(), "args": set()})
        step = getattr(e, "step_count", -1)
        rec["n"] += 1
        rec["first"] = step if rec["first"] is None else rec["first"]
        rec["last"] = step
        rec["steps"].add(step)
        if arg is not None:
            rec["args"].add(str(arg)[:40])

    def __getattr__(self, name):
        e = object.__getattribute__(self, "_e")
        value = getattr(e, name)
        if callable(value) and not isinstance(value, type) and name not in ("model", "data"):
            spy = self

            def wrapped(*a, **k):
                spy._note(name + "()", a[0] if a and isinstance(a[0], str) else (getattr(a[0], "part", None) if a else None))
                return value(*a, **k)
            return wrapped
        self._note(name)
        return value

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_e"), name, value)

    def access_summary(self):
        out = {}
        for k, r in object.__getattribute__(self, "_log").items():
            out[k] = {"n": r["n"], "first": r["first"], "last": r["last"], "distinct_steps": len(r["steps"]),
                      "args": sorted(r["args"])[:8]}
        return out


@app.function(cpu=2.0, memory=6144, timeout=1800, max_containers=16)
def run_rep(task: str, seed: int, module: str = "expert_ref.skills_036a9ad", max_steps: int = 1200,
            mode: str = "") -> dict:
    """mode "" = full ground truth; else comma list for expert_ref.restricted: restricted (in-hand estimate, no
    contacts/goal checks), noise=MM, rot=DEG, miss=P, seat=MM, seatdeg=DEG, twin (part-free safety preview)."""
    import importlib
    import os
    import sys
    import time
    import traceback

    sys.path[:0] = ["/opt/rc-eval", "/submission"]
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog

    catalog = builtin_catalog()
    load_packs("/submission/infra/mock_tasks", catalog)
    out = {"task": task, "seed": seed, "module": module, "mode": mode,
           "safety_stop_env": os.environ.get("RC_SAFETY_STOP", "")}
    t0 = time.time()
    spy = None
    try:
        Expert = importlib.import_module(module).Expert
        env = catalog.make(task)
        env.render = False
        restricted = None
        if mode:
            from expert_ref.restricted import RestrictedEnv, RestrictedExpert

            opts = dict(kv.partition("=")[::2] for kv in mode.split(","))
            restricted = RestrictedEnv(env, noise_mm=float(opts.get("noise") or 0), rot_deg=float(opts.get("rot") or 0),
                                       miss=float(opts.get("miss") or 0), seat_mm=float(opts.get("seat") or 0),
                                       seat_deg=float(opts.get("seatdeg") or 0),
                                       inhand_mm=float(opts["inhand"]) if "inhand" in opts else None,
                                       inhand_deg=float(opts["inhandrot"]) if "inhandrot" in opts else None,
                                       observe=opts.get("observe") or "live", checks=opts.get("checks") or "est")
            Expert = RestrictedExpert
            Expert.twin = "twin" in opts
            Expert.cap = float(opts["cap"]) if opts.get("cap") else None
        spy = EnvSpy(restricted if restricted is not None else env)
        ex = Expert(task, 0, False, False, catalog=catalog, max_steps=max_steps, headless=True, env=spy)
        if restricted is not None:
            restricted.expert = ex
        phases = {}

        def profile(expert, _delta, _grip):
            phases[expert.phase] = phases.get(expert.phase, 0) + 1

        ex.record_command = profile
        reason = ex.run(seed)
        out["instruction"] = ex.instruction
        out.update(success=bool(ex.success), score=float(ex.score), steps=int(ex.steps), expert_end=reason,
                   quality=float(env.hold_quality) if ex.success else None,
                   quality_limit=env.hold_quality_limit if ex.success else None)
        stop = ex.protective_stop or env.protective_stop
        if stop is not None:
            out["stop"] = stop
        out["end_reason"] = ("protective_stop" if stop is not None else "success" if ex.success
                             else "step_limit" if ex.steps >= max_steps else reason)
        out["phases"] = phases
        goals = []
        for g in env.task.goals:
            seat_pos, _ = env.seated_pose(g)
            pos, _ = env.part_pose(g.part)
            goals.append({"part": g.part, "seat": g.seat or f"on:{g.on}", "met": bool(env._goal_ok(g)),
                          "dxy_mm": round(1000 * float(((pos[:2] - seat_pos[:2]) ** 2).sum() ** 0.5), 1),
                          "dz_mm": round(1000 * float(pos[2] - seat_pos[2]), 1)})
        out["goals"] = goals
        ev = env.last_eval
        out["counted"] = getattr(ev, "counted", None) if ev is not None else None
        if restricted is not None:
            out["events"] = [list(e) for e in restricted.events][:40]
    except Exception as exc:
        out.update(success=False, score=0.0, end_reason="expert_error", error=f"{type(exc).__name__}: {exc}",
                   trace=traceback.format_exc()[-1500:])
    if spy is not None:
        out["access"] = spy.access_summary()
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def _seeds(spec: str) -> list[int]:
    seeds = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        seeds += list(range(int(a), int(b or a) + 1))
    return seeds


@app.local_entrypoint()
def main(tasks: str = "bolt_to_tray", seeds: str = "9000-9001", module: str = "expert_ref.skills_036a9ad",
         max_steps: int = 1200, out: str = "", modes: str = ""):
    from collections import Counter
    from statistics import mean

    mode_list = modes.split(";") if modes else [""]
    jobs = [(t, s, module, max_steps, m) for m in mode_list for t in tasks.split(",") for s in _seeds(seeds)]
    rows = list(run_rep.starmap(jobs, return_exceptions=True))
    rows = [r if isinstance(r, dict) else {"task": "?", "end_reason": "infra_error", "error": repr(r)} for r in rows]
    for m in mode_list:
      print(f"\nmode {m!r}\n{'task':30s} {'done':>6s} {'pts':>7s} {'steps':>6s} {'Q':>5s} {'stops':>5s}  end reasons")
      for t in tasks.split(","):
        rs = [r for r in rows if r.get("task") == t and r.get("mode", "") == m]
        if not rs:
            continue
        ok = [r for r in rs if r.get("success")]
        print(f"{t:30s} {len(ok):3d}/{len(rs):<2d} {mean(r.get('score', 0.0) for r in rs):7.2f} "
              f"{mean(r['steps'] for r in ok) if ok else 0:6.0f} {mean(r['quality'] for r in ok) if ok else 0:5.2f} "
              f"{sum(r.get('end_reason') == 'protective_stop' for r in rs):5d}  {dict(Counter(r.get('end_reason') for r in rs))}")
    errs = [r for r in rows if r.get("error")]
    if errs:
        print(f"\n{len(errs)} errors, first: {errs[0].get('error')}\n{errs[0].get('trace', '')[-800:]}")
    if out:
        pathlib.Path(out).write_text(json.dumps(rows, indent=1, default=str))
        print("wrote", out)
