"""Survey-view fixture fit bias under render ablations. usage: ablate.py profile seed0 n abl[,abl..] tasks..."""
import sys, os, json, base64, math, collections
from io import BytesIO
sys.path[:0] = ["/home/user/reality-check/reality-check-practice/engine", os.environ.get("FB_TREE", "/home/user/reality-check/fixbias")]
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco
from PIL import Image
from rc_engine.episode import EpisodeManager, encode_obs
from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog
from policy.camera_geometry import camera_rig, WIDTH, HEIGHT
from policy import fixture_pose
from policy.skills import palm_kinematics, ROBOT_HOME_Q, TABLE_Z

def ik(q0, position, rotation, iterations=300):
    q = np.array(q0, float)
    for _ in range(iterations):
        p, r, jac = palm_kinematics(q)
        err = np.r_[position - p, 0.5 * sum(np.cross(r[:, i], rotation[:, i]) for i in range(3))]
        if np.linalg.norm(err) < 1e-7: break
        q = q + jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
    return q

def frames_of(obs):
    imgs = []
    for cam in ("left", "wrist", "right"):
        with Image.open(BytesIO(base64.b64decode(obs["images"][cam]))) as im:
            imgs.append(np.asarray(im.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)))
    return np.stack(imgs)

def Rz(t): c, s = math.cos(t), math.sin(t); return np.array([[c, -s], [s, c]])

def apply(env, abl):
    m = env.model
    body = m.geom("fixture_body_visual").id; text = m.geom("fixture_text_visual").id
    mat = m.geom_matid[body]
    if getattr(env, "_fb_model", None) is not m:
        env._fb_model = m
        env._fb_saved = (m.geom_matid.copy(), m.geom_rgba.copy(), m.geom_group.copy())
    m.geom_matid[:], m.geom_rgba[:], m.geom_group[:] = env._fb_saved
    if abl in ("notext",):
        m.geom_matid[text] = mat
    if abl in ("nofingers", "boxes_nofingers"):
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if m.body(b).name.startswith("gripper/") and m.geom_group[g] < 3:
                m.geom_group[g] = 4
    if abl in ("boxes", "boxes_nofingers"):
        m.geom_group[body] = 4; m.geom_group[text] = 4
        for g in range(m.ngeom):
            n = m.geom(g).name
            if n.startswith("fixture_box_") or n.startswith("fixture_piece_"):
                m.geom_group[g] = 1; m.geom_matid[g] = -1; m.geom_rgba[g] = m.mat_rgba[mat]

if __name__ == "__main__":
    profile, s0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); abls = sys.argv[4].split(","); tasks = sys.argv[5:]
    cat = builtin_catalog()
    load_packs("/home/user/reality-check/fixbias/infra/mock_tasks", cat)
    rot = palm_kinematics(ROBOT_HOME_Q)[1]
    acc = collections.defaultdict(list)
    views = [tuple(map(float, v.split(":"))) for v in os.environ.get("FB_VIEWS", "0.70:-0.33").split(",")]
    save = os.environ.get("FB_SAVE")
    for task in tasks:
        mgr = EpisodeManager({task: cat.make(task)}, jpeg_quality=90)
        for seed in range(s0, s0 + n):
            p = mgr.reset({"task_id": task, "seed": seed, "options": {"profile": profile}})
            env = mgr.env; ep = env.episode
            gt = np.array([ep.fixture.x, ep.fixture.y, ep.fixture.yaw])
            row = {}
            for vx, vy in views:
                q = ik(ROBOT_HOME_Q, np.array([vx, vy, TABLE_Z + 0.40]), rot)
                env.data.qpos[:6] = q; env.data.qvel[:] = 0
                mujoco.mj_forward(env.model, env.data); env._refresh_scene_kinematics()
                rig = camera_rig(q)
                for abl in abls:
                    apply(env, abl)
                    fw = frames_of(encode_obs(env.spec, 0, env._obs(), 90))
                    if save: Image.fromarray(fw[1]).save(f"{save}/{task}_{seed}_{vx}_{abl}.png")
                    f = fixture_pose.estimate_fixture(fw, rig, prior=gt, views=(1,))
                    if f is not None:
                        row[f"{abl}@{vx},{vy}"] = np.r_[Rz(gt[2]).T @ (f[:2] - gt[:2]) * 1000, math.degrees(f[2] - gt[2])]
                apply(env, "base")
            for k, v in row.items(): acc[k].append(v)
            print(task, seed, {k: v.round(2).tolist() for k, v in row.items()}, flush=True)
    for k, v in sorted(acc.items()):
        v = np.array(v); print(f"{k:22s} n={len(v)} mean(x,y mm; yaw deg)={v.mean(0).round(3)} sd={v.std(0).round(3)}")
