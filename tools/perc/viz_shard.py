"""Draw ground-truth projections on a few frames of a shard (sanity check). Not part of the policy."""
import json, sys
import cv2, numpy as np
sys.path.insert(0, "/home/user/reality-check/perception")
from policy.camera_geometry import project

path, out = sys.argv[1], sys.argv[2]
z = np.load(path)
rows = json.loads(bytes(z["labels"]).decode())
offs = np.r_[0, np.cumsum(z["lengths"])]
tiles = []
for i in range(0, len(rows), max(1, len(rows) // 12))[:12]:
    r = rows[i]
    img = cv2.imdecode(z["jpeg"][offs[i]:offs[i + 1]], cv2.IMREAD_COLOR)
    cam = np.array(r["cam_mj"]); rig = np.array(r["cam_rig"])
    print(r["view"], r["task"], "cam pos diff mm", np.round(1000 * (cam[:3] - rig[:3]), 2), "rot diff", np.abs(cam[3:12] - rig[3:12]).max().round(5), "fov", cam[12], rig[12])
    for p, v in zip(r["parts"], r["vis"]):
        for key, col in (("centre", (0, 0, 255)), ("tip", (0, 255, 0)), ("head", (255, 0, 0))):
            if key not in p: continue
            xy, ok = project(np.array(p[key]), rig)
            u, vv = int(xy[0] * 640), int(xy[1] * 360)
            cv2.circle(img, (u, vv), 3, col, -1)
        xy, ok = project(np.array(p["centre"]), rig)
        cv2.putText(img, f'{p["sku"][:9]} {p["pose"]} {v["px"]}', (int(xy[0] * 640) + 4, int(xy[1] * 360)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    tiles.append(img)
while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[j:j + 3]) for j in range(0, len(tiles), 3)])
cv2.imwrite(out, grid)
