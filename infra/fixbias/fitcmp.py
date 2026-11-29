"""Offline fixture-fit bias: pipeline-like survey (wrist) fit and hover refine, per silhouette model, vs GT.

usage: fitcmp.py hovers.json K N   (worker K of N; one JSON line per hover entry)
Models: env FC_MODELS (comma list of sharp,chamfer,chamfer_hp...). Stage errors = target-seat error in the GT fixture
frame (mm) plus yaw (deg).
"""
import sys, os, json, base64, math
from io import BytesIO
from itertools import product
from pathlib import Path
sys.path[:0] = ["/home/user/reality-check/reality-check-practice/engine", os.environ.get("FB_TREE", "/home/user/reality-check/fixbias")]
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco
from PIL import Image
from rc_engine.episode import EpisodeManager, encode_obs
from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog
from policy.camera_geometry import calibrated_rig, WIDTH, HEIGHT
from policy.side_calibration import SideCalibrator
from policy import fixture_pose
from policy.skills import palm_kinematics, ROBOT_HOME_Q, TABLE_Z

SHARP = [np.array(list(product((-0.125, -0.026), (-0.115, 0.115), (0., 0.022)))),
         np.array(list(product((-0.026, 0.125), (-0.115, 0.115), (0., 0.115))))]
CHAMF = [SHARP[0], np.array([*product((-0.026, 0.125), (-0.115, 0.115), (0., 0.113)),
                             *product((-0.024, 0.123), (-0.113, 0.113), (0.115,))])]
MODELS = {"sharp": SHARP, "chamfer": CHAMF}
SEATS = {s[0]: np.array(s[3][:2]) for s in fixture_pose.SEATS}
ORIG_BOUNDARY = fixture_pose._boundary


def boundary_shift(shift):
    """Contour pixels pushed `shift` px along the outward normal (sub-pixel edge correction)."""
    import cv2
    from scipy.spatial import cKDTree

    def _b(rgb, occluder=None):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (76, 48, 28), (112, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < 140:
            return None
        p = contour[:, 0].astype(float)
        t = np.roll(p, -2, 0) - np.roll(p, 2, 0)
        n = np.c_[t[:, 1], -t[:, 0]]
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        # orient outward: signed area sign
        area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
        n *= 1 if area > 0 else -1
        q = p + shift * n
        keep = (contour[:, 0] > 2).all(axis=1) & (contour[:, 0] < fixture_pose.SIZE - 3).all(axis=1)
        if occluder is not None:
            keep &= ~occluder[contour[:, 0, 1], contour[:, 0, 0]]
        return cKDTree(q[keep])
    return _b


def use(model):
    model, _, fl = model.partition("+")
    fixture_pose.FINGERS = fl.startswith("f")
    fixture_pose.HOVER_FINGERS = fl.startswith("fh")
    fl = fl.replace("fh", "f")
    pad = int(fl[1:]) if fl[1:] else 2
    if pad != fixture_pose._FINGER_PAD:
        fixture_pose._FINGER_PAD, fixture_pose._FINGER_MASK = pad, None
    model, _, it = model.partition("#")
    name, _, hp = model.partition("@")
    fixture_pose._BOXES = MODELS[name]
    fixture_pose._boundary = boundary_shift(float(hp)) if hp else ORIG_BOUNDARY
    fixture_pose.ITERS, fixture_pose.NFEV = (int(it.split("x")[0]), int(it.split("x")[1])) if it else (7, 10)


def ik(q0, position, rotation, iterations=300):
    q = np.array(q0, float)
    for _ in range(iterations):
        p, r, jac = palm_kinematics(q)
        err = np.r_[position - p, 0.5 * sum(np.cross(r[:, i], rotation[:, i]) for i in range(3))]
        if np.linalg.norm(err) < 1e-7:
            break
        q = q + jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
    return q, np.linalg.norm(err)


def frames_of(obs):
    imgs = []
    for cam in ("left", "wrist", "right"):
        with Image.open(BytesIO(base64.b64decode(obs["images"][cam]))) as im:
            imgs.append(np.asarray(im.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)))
    return np.stack(imgs)


def Rz(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s], [s, c]])


def bolt_extent(env, name):
    m, b = env.model, env.part_body[name]
    xs = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_dataid[g] >= 0 and m.geom_type[g] == 7:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            q = np.zeros(9); mujoco.mju_quat2Mat(q, m.geom_quat[g])
            xs.append(v @ q.reshape(3, 3).T + m.geom_pos[g])
    v = np.concatenate(xs)
    return v[:, 0].min(), v[:, 0].max()


def place_bolt(env, name, e1, e2):
    lo, hi = bolt_extent(env, name)
    e1, e2 = np.asarray(e1), np.asarray(e2)
    u = (e2 - e1) / np.linalg.norm(e2 - e1)
    a = np.array([0, 0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0, 0])
    y = np.cross(u, a); y /= np.linalg.norm(y); z = np.cross(u, y)
    R = np.column_stack((u, y, z)); pos = e1 - lo * u
    quat = np.zeros(4); mujoco.mju_mat2Quat(quat, R.ravel())
    m = env.model; b = env.part_body[name]; j = m.body_jntadr[b]; adr = m.jnt_qposadr[j]
    env.data.qpos[adr:adr + 3] = pos; env.data.qpos[adr + 3:adr + 7] = quat
    env.data.qvel[m.jnt_dofadr[j]:m.jnt_dofadr[j] + 6] = 0


def seat_err(f, gt, seat):
    if f is None:
        return None
    loc = SEATS[seat]
    se = Rz(gt[2]).T @ ((f[:2] + Rz(f[2]) @ loc) - (gt[:2] + Rz(gt[2]) @ loc)) * 1000
    return [round(float(se[0]), 3), round(float(se[1]), 3), round(math.degrees(f[2] - gt[2]), 4)]


def best(fits):
    fits = [f for f in fits if f is not None]
    return min(fits, key=lambda f: f[1])[0] if fits else None


if __name__ == "__main__":
    hov = json.load(open(sys.argv[1])); K, N = int(sys.argv[2]), int(sys.argv[3])
    models = os.environ.get("FC_MODELS", "sharp,chamfer").split(",")
    profile = os.environ.get("FC_PROFILE", "public")
    seen, sel = set(), []
    for h in hov:
        k = (h["task"], h["seed"], h["seat"], h.get("profile"))
        if k in seen:
            continue
        seen.add(k); sel.append(h)
    done = set()
    if os.environ.get("FC_DONE"):
        import glob
        for f in glob.glob(os.environ["FC_DONE"]):
            for line in open(f):
                try:
                    r = json.loads(line); done.add((r["task"], r["seed"], r.get("seat"), r.get("profile")))
                except Exception:
                    pass
    sel = [h for h in sel if (h["task"], h["seed"], h["seat"], h.get("profile")) not in done][K::N]
    cat = builtin_catalog(); load_packs(os.environ.get("FB_TREE", "/home/user/reality-check/fixbias") + "/infra/mock_tasks", cat)
    load_packs(os.environ.get("FB_TREE", "/home/user/reality-check/fixbias") + "/infra/stress_tasks", cat)
    cal = SideCalibrator(Path("/home/user/reality-check/work/release/weights"))
    home_rot = palm_kinematics(ROBOT_HOME_Q)[1]
    mgrs = {}
    for h in sel:
        task = h["task"]
        if task not in mgrs:
            mgrs[task] = EpisodeManager({task: cat.make(task)}, jpeg_quality=90)
        mgr = mgrs[task]
        p = mgr.reset({"task_id": task, "seed": h["seed"], "options": {"profile": h.get("profile", profile)}})
        obs = p["observation"]; env = mgr.env; ep = env.episode; m, d = env.model, env.data
        gt = np.array([ep.fixture.x, ep.fixture.y, ep.fixture.yaw])
        if "gt" in h and np.abs(gt - h["gt"]).max() > 2e-3:
            print(json.dumps({"skip": "gt mismatch", "task": task, "seed": h["seed"]}), flush=True); continue
        out = {"task": task, "seed": h["seed"], "seat": h["seat"], "profile": h.get("profile", profile), "online": seat_err(np.array(h["est"]), gt, h["seat"]) if "est" in h else None}
        f0 = frames_of(obs); corr, counts = cal.estimate(f0)
        if os.environ.get("FC_RENDER"):
            sys.path.insert(0, "/home/user/reality-check/fixbias/infra/fixbias")
            from ablate import apply
            apply(env, os.environ["FC_RENDER"])
        side_rig = calibrated_rig(obs["proprio"]["joint_pos"], corr)
        # survey
        q, _ = ik(ROBOT_HOME_Q, np.array([0.70, -0.33, TABLE_Z + 0.40]), home_rot)
        d.qpos[:6] = q; d.qvel[:] = 0
        mujoco.mj_forward(m, d); env._refresh_scene_kinematics()
        fs = frames_of(encode_obs(env.spec, 0, env._obs(), 90)); rig_s = calibrated_rig(q, corr)
        survey = {}
        for M in models:
            use(M)
            side = fixture_pose.estimate_fixture(f0, side_rig)
            fits = [fixture_pose.estimate_fixture(fs, rig_s, views=(1,), with_cost=True, open_gripper=True)]
            if side is not None:
                fits.append(fixture_pose.estimate_fixture(fs, rig_s, prior=side, views=(1,), with_cost=True, open_gripper=True))
            survey[M] = best(fits)
            if survey[M] is None:
                survey[M] = side
            out[f"side/{M}"] = seat_err(side, gt, h["seat"])
            out[f"survey/{M}"] = seat_err(survey[M], gt, h["seat"])
            g = fixture_pose.estimate_fixture(fs, rig_s, prior=gt, views=(1,), open_gripper=True)
            out[f"survey_gt/{M}"] = seat_err(g, gt, h["seat"])
        # hover
        q, e = ik(obs["proprio"]["joint_pos"], np.array(h["palm"]), np.array(h["R"]).reshape(3, 3)) if "palm" in h else (None, 1)
        if e < 1e-4:
            palm = np.array(h["palm"]) + [0, 0, 0.187]
            held = min(h["parts"].items(), key=lambda kv: np.linalg.norm(np.mean(kv[1], 0) - palm), default=None)
            d.ctrl[env.grip_act] = env.grip_closed_ctrl
            for _ in range(300):
                d.qpos[:6] = q; d.qvel[:6] = 0
                mujoco.mj_step(m, d)
            d.qpos[:6] = q; d.qvel[:] = 0
            if held is not None and np.linalg.norm(np.mean(held[1], 0) - palm) < 0.2:
                place_bolt(env, held[0], *held[1])
            mujoco.mj_forward(m, d); env._refresh_scene_kinematics()
            fh = frames_of(encode_obs(env.spec, 0, env._obs(), 90)); rig_h = calibrated_rig(q, corr)
            frac = float(np.clip((d.qpos[env.grip_qadr] - env.grip_closed_q) / (env.grip_open_q - env.grip_closed_q), 0, 1))
            out["grip"] = round(frac, 3)
            if os.environ.get("FC_SAVE"):
                Image.fromarray(fh[1]).save(f"{os.environ['FC_SAVE']}/{task}_{h['seed']}_{h['seat']}.png")
            for M in models:
                use(M)
                prior = survey[M]
                fit = fixture_pose.estimate_fixture(fh, rig_h, prior=prior, views=(1,), gripper=frac) if prior is not None else None
                final = prior if fit is None or np.linalg.norm(fit[:2] - prior[:2]) > 0.03 else fit
                out[f"hover/{M}"] = seat_err(final, gt, h["seat"])
                out[f"hover_fit/{M}"] = None if fit is None else 1
                g = fixture_pose.estimate_fixture(fh, rig_h, prior=gt, views=(1,), gripper=frac)
                out[f"hover_gt/{M}"] = seat_err(g, gt, h["seat"])
        print(json.dumps(out), flush=True)
