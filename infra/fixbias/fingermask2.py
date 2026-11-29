"""Finger masks vs gripper opening (obs gripper fraction), 256x144 wrist image."""
import sys, os
sys.path[:0] = ["/home/user/reality-check/reality-check-practice/engine", "/home/user/reality-check/fixbias"]
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, cv2
from rc_engine.episode import EpisodeManager
from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog
from policy.camera_geometry import WIDTH, HEIGHT
from policy.skills import palm_kinematics, ROBOT_HOME_Q, TABLE_Z
cat = builtin_catalog(); load_packs("/home/user/reality-check/fixbias/infra/mock_tasks", cat)
mgr = EpisodeManager({"c_hole_m16": cat.make("c_hole_m16")}, jpeg_quality=90)
p = mgr.reset({"task_id": "c_hole_m16", "seed": 9300, "options": {"profile": "public"}})
env = mgr.env; m, d = env.model, env.data
q = np.array(ROBOT_HOME_Q)
cam = [c for c in env.spec.cameras if c.name == "wrist"][0]
r = mujoco.Renderer(m, cam.height, cam.width)
out = {}
for g in np.linspace(1, 0, 21):
    d.ctrl[env.grip_act] = env.grip_closed_ctrl + g * (env.grip_open_ctrl - env.grip_closed_ctrl)
    for _ in range(600):
        d.qpos[:6] = q; d.qvel[:6] = 0
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    frac = float(np.clip((d.qpos[env.grip_qadr] - env.grip_closed_q) / (env.grip_open_q - env.grip_closed_q), 0, 1))
    r.update_scene(d, camera="wrist"); r.enable_segmentation_rendering(); seg = r.render().copy(); r.disable_segmentation_rendering()
    gid, typ = seg[..., 0], seg[..., 1]
    grip = np.zeros(gid.shape, bool)
    for gg in np.unique(gid[(typ == mujoco.mjtObj.mjOBJ_GEOM) & (gid >= 0)]):
        if m.body(m.geom_bodyid[gg]).name.startswith("gripper/"):
            grip |= gid == gg
    small = cv2.resize(grip.astype(np.float32), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA) > 0
    out[round(frac, 3)] = small
    print(f"ctrl g={g:.1f} frac={frac:.3f} px={small.sum()}", flush=True)
np.savez_compressed("fingers_by_frac21.npz", fracs=np.array(list(out)), masks=np.stack(list(out.values())))
