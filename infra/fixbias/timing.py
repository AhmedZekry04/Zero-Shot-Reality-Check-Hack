import sys, os, time
sys.argv = ["x", "surv.json", "0", "1"]
exec(open("fitcmp.py").read().split('if __name__ == "__main__":')[0])
import json
cat = builtin_catalog(); load_packs("/home/user/reality-check/fixbias/infra/mock_tasks", cat)
mgr = EpisodeManager({"c_hole_m24": cat.make("c_hole_m24")}, jpeg_quality=90)
p = mgr.reset({"task_id": "c_hole_m24", "seed": 9601, "options": {"profile": "public"}})
env = mgr.env; d = env.data; m = env.model
cal = SideCalibrator(Path("/home/user/reality-check/work/release/weights"))
f0 = frames_of(p["observation"]); corr, _ = cal.estimate(f0)
q, _ = ik(ROBOT_HOME_Q, np.array([0.70, -0.33, TABLE_Z + 0.40]), palm_kinematics(ROBOT_HOME_Q)[1])
d.qpos[:6] = q; mujoco.mj_forward(m, d); env._refresh_scene_kinematics()
fs = frames_of(encode_obs(env.spec, 0, env._obs(), 90)); rig = calibrated_rig(q, corr)
for M in ("sharp", "chamfer#15x10+f"):
    use(M); t = time.time()
    for _ in range(3):
        a = fixture_pose.estimate_fixture(fs, rig, views=(1,), with_cost=True, open_gripper=True)
    print(M, "free fit s", round((time.time() - t) / 3, 2), a[1] if a else None)
