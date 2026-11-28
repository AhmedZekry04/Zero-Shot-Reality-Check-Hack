"""Local horizontal registration of a visually identified fastener at grasp hover."""
import base64

import cv2
import mujoco
import numpy as np

from .camera_geometry import project


def wrist_offset(model, sku, position, rotation, camera, wrist_jpeg):
    """Match the projected public part outline to RGB edges. All poses are camera estimates."""
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"part_{sku}_visual")
    if geom < 0 or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
        return None
    gray = cv2.imdecode(np.frombuffer(base64.b64decode(wrist_jpeg), np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    mesh = model.geom_dataid[geom]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    local = np.empty(9)
    mujoco.mju_quat2Mat(local, model.geom_quat[geom])
    body = vertices @ local.reshape(3, 3).T + model.geom_pos[geom]
    uv, visible = project(body @ rotation.T + position, camera)
    if not visible.all():
        return None
    size = np.array(gray.shape[::-1])
    pixels = np.rint(uv * size - .5).astype(np.int32)
    lower = np.maximum(pixels.min(axis=0) - 32, 0)
    upper = np.minimum(pixels.max(axis=0) + 33, size)
    roi = gray[lower[1]:upper[1], lower[0]:upper[0]]
    if roi.size == 0:
        return None
    mask = np.zeros(roi.shape, np.uint8)
    start = model.mesh_faceadr[mesh]
    faces = model.mesh_face[start:start + model.mesh_facenum[mesh]]
    for triangle in (pixels - lower)[faces]:
        cv2.fillConvexPoly(mask, triangle, 255)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    outline = max(contours, key=cv2.contourArea)[:, 0]
    if len(outline) < 30:
        return None
    edges = cv2.Canny(cv2.GaussianBlur(roi, (3, 3), 0), 25, 70)
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
    # Search board-plane translations in metres at the previously measured height.
    grid = np.arange(-.010, .011, .001)
    dx, dy = np.meshgrid(grid, grid)
    shifts = np.column_stack((dx.ravel(), dy.ravel(), np.zeros(dx.size)))
    motion = (project(position + shifts, camera)[0] - project(position, camera)[0]) * size
    points = (outline[None, ::2] + motion[:, None]).astype(np.float32)
    errors = cv2.remap(distance, points, None, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=10.)
    cost = np.mean(np.minimum(errors, 5.), axis=1)
    best = cost.argmin()
    delta = shifts[best, :2]
    separated = np.linalg.norm(shifts[:, :2] - delta, axis=1) >= .004
    if (np.linalg.norm(delta) > .009 or np.mean(errors[best] <= 2.) < .65
            or cost[separated].min() - cost[best] < .35):
        return None
    return delta * min(1., .006 / max(np.linalg.norm(delta), 1e-8))
