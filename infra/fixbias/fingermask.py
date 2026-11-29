"""Wrist-image pixels covered by the open gripper (fingers), at the policy's 256x144 resolution.
usage: fingermask.py task seed [gripper_frac]"""
import sys, os, json, math
sys.path[:0] = ["/home/user/reality-check/reality-check-practice/engine", "/home/user/reality-check/fixbias"]
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, cv2
from rc_engine.episode import EpisodeManager
from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog
from policy.camera_geometry import WIDTH, HEIGHT
from policy.skills import palm_kinematics, ROBOT_HOME_Q, TABLE_Z

def ik(q0, position, rotation, iterations=300):
    q = np.array(q0, float)
    for _ in range(iterations):
        p, r, jac = palm_kinematics(q)
        err = np.r_[position - p, 0.5 * sum(np.cross(r[:, i], rotation[:, i]) for i in range(3))]
        if np.linalg.norm(err) < 1e-7: break
        q = q + jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
    return q

task, seed = sys.argv[1], int(sys.argv[2])
cat = builtin_catalog(); load_packs("/home/user/reality-check/fixbias/infra/mock_tasks", cat)
mgr = EpisodeManager({task: cat.make(task)}, jpeg_quality=90)
p = mgr.reset({"task_id": task, "seed": seed, "options": {"profile": "public"}})
env = mgr.env; m, d = env.model, env.data
masks = []
for xy in ((0.70, -0.33), (0.70, -0.45), (0.55, -0.2)):
    q = ik(ROBOT_HOME_Q, np.array([xy[0], xy[1], TABLE_Z + 0.40]), palm_kinematics(ROBOT_HOME_Q)[1])
    d.qpos[:6] = q; d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    cam = [c for c in env.spec.cameras if c.name == "wrist"][0]
    r = mujoco.Renderer(m, cam.height, cam.width)
    r.update_scene(d, camera="wrist")
    r.enable_segmentation_rendering()
    seg = r.render().copy()
    r.disable_segmentation_rendering()
    gid = seg[..., 0]; typ = seg[..., 1]
    grip = np.zeros(gid.shape, bool)
    for g in np.unique(gid[(typ == mujoco.mjtObj.mjOBJ_GEOM) & (gid >= 0)]):
        b = m.geom_bodyid[g]
        name = m.body(b).name
        if name.startswith("gripper/") or "wrist" in name or "robot" in name:
            grip |= gid == g
    small = cv2.resize(grip.astype(np.float32), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    masks.append(small > 0)
    print(xy, cam.width, cam.height, "gripper px", grip.sum(), "small", (small > 0).sum(),
          "bodies", sorted({m.body(m.geom_bodyid[g]).name for g in np.unique(gid[(typ == 5) & (gid >= 0)])})[:30])
print("identical across views:", all((x == masks[0]).all() for x in masks))
mk = masks[0].astype(np.uint8) * 255
cv2.imwrite("/tmp/claude-1000/-home-user-reality-check/3f10085e-65fc-413d-ace8-ae2d46a082cb/scratchpad/fixbias2/fingermask.png", mk)
cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
for c in cs:
    a = cv2.approxPolyDP(c, 0.7, True)[:, 0]
    print(len(c), "->", len(a), a.tolist())
