"""Training-only wrist-view geometry shared with the demonstration replay renderer."""


def _ik(target, rotation, q0):
    import numpy as np
    from policy.skills import palm_kinematics
    q = np.array(q0, float)
    for _ in range(400):
        p, r, jac = palm_kinematics(q)
        e = np.r_[target - p, 0.5 * sum(np.cross(r[:, i], rotation[:, i]) for i in range(3))]
        if np.linalg.norm(e) < 1e-7:
            break
        q += jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), e)
    p, r, _ = palm_kinematics(q)
    return q, bool(np.linalg.norm(p - target) < 1e-4 and np.linalg.norm(r - rotation) < 1e-3)


def _rotz(a):
    import numpy as np
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _part_info(env, name):
    import math
    import mujoco
    import numpy as np
    m, b = env.model, env.part_body[name]
    xs = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_dataid[g] >= 0:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            q = np.zeros(9)
            mujoco.mju_quat2Mat(q, m.geom_quat[g])
            xs.append(v @ q.reshape(3, 3).T + m.geom_pos[g])
    v = np.concatenate(xs) if xs else None
    part = env._parts[name].part
    info = {"centre_local": ((v.min(0) + v.max(0)) / 2).tolist() if v is not None else [0, 0, 0]}
    if part.shape == "bolt" and v is not None:
        info["x_lo"], info["x_hi"] = float(v[:, 0].min()), float(v[:, 0].max())
    if part.shape == "nut" and v is not None:
        c = v[np.argmax(np.hypot(v[:, 0], v[:, 1]))]
        info["corner"] = math.atan2(c[1], c[0])
    return info


def _labels(env, name, info, base_z):
    """Identical to infra/perc/datagen.py::_labels."""
    import math
    import numpy as np
    pos, rot = env.part_pose(name)
    part = env._parts[name].part
    centre = pos + rot @ np.asarray(info["centre_local"]) - [0, 0, base_z]
    kind = part.shape
    row = {"name": name, "sku": part.part_id, "kind": kind, "centre": centre.tolist(), "rot": rot.ravel().tolist()}
    if kind == "bolt":
        axis = rot[:, 0]
        az = float(axis[2])
        pose = "lying" if abs(az) < 0.26 else ("standing" if az < -0.94 else ("upright" if az > 0.94 else "leaning"))
        row["axis"] = axis.tolist()
        row["tip"] = (pos + rot[:, 0] * info["x_lo"] - [0, 0, base_z]).tolist()
        row["head"] = (pos + rot[:, 0] * info["x_hi"] - [0, 0, base_z]).tolist()
    else:
        axis = rot[:, 2]
        pose = "flat" if abs(float(axis[2])) > 0.9 else "edge"
        row["axis"] = axis.tolist()
        if kind == "nut":
            nb = np.array([math.cos(info["corner"] + math.pi / 6), math.sin(info["corner"] + math.pi / 6), 0.0])
            nw = rot @ nb
            row["yaw"] = math.atan2(nw[1], nw[0]) % (math.pi / 3)
    row["pose"] = pose
    return row
