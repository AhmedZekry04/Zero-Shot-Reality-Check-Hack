import argparse
import collections
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

parser = argparse.ArgumentParser(description="Audit the pinned LeRobot frame and episode metadata")
parser.add_argument("--dataset", type=Path, required=True)
root = parser.parse_args().dataset
j = lambda p: json.loads((root / p).read_text())
table = pa.concat_tables([pq.ParquetFile(p).read() for p in sorted(root.glob("data/*/*.parquet"))])
columns = {name: np.asarray(table[name].to_pylist()) for name in table.column_names}
assert all(table[name].null_count == 0 and np.isfinite(v).all() for name, v in columns.items())
q, v, a = (columns[x] for x in ("observation.state", "observation.velocity", "action"))
i, e, f, ts, done, task = (columns[x] for x in ("index", "episode_index", "frame_index", "timestamp", "next.done", "task_index"))
d = a[:, :6] - q[:, :6]
step = np.max(np.abs(d), axis=1)
prov = j("conversion_provenance.json")
meta_path = next(root.glob("meta/episodes/*/*.parquet"))
meta = pq.read_table(meta_path, columns=["episode_index", "length", "dataset_from_index", "dataset_to_index"]).to_pylist()
tasks = j("meta/task_ids.json")
assert len(prov) == len(meta) == len(np.unique(e)) == 90
assert len(i) == j("meta/info.json")["total_frames"] and np.array_equal(i, np.arange(len(i)))
adj = np.flatnonzero(e[:-1] == e[1:])
max_time_error = 0
for p, m in zip(prov, meta, strict=True):
    ep = p["episode_index"]
    x = e == ep
    assert m["episode_index"] == ep and m["length"] == p["frames"] == x.sum()
    assert (i[x][0], i[x][-1] + 1) == (m["dataset_from_index"], m["dataset_to_index"])
    assert np.array_equal(f[x], np.arange(x.sum())) and np.flatnonzero(done[x]).tolist() == [x.sum() - 1]
    assert len(set(task[x])) == 1 and tasks[str(task[x][0])] == p["task_id"]
    max_time_error = max(max_time_error, np.max(np.abs(np.diff(ts[x]) - .05)))
assert max_time_error < 2e-6
assert np.array_equal(a[adj, :6], q[adj + 1, :6])
print(f"PASS: {len(i)} non-null finite rows; {len(meta)} episode lengths, IDs, tasks, boundaries and terminal flags; 20 Hz grid max jitter {max_time_error:.3g}s; {len(adj)} exact nonterminal action/next-state matches")
print("absolute action min", a.min(axis=0).round(5), "max", a.max(axis=0).round(5))
print("delta min", d.min(axis=0).round(5), "max", d.max(axis=0).round(5))
print("maxabs per row p50,p95,p99,max", np.percentile(step, [50,95,99,100]))
print("overshoot components per joint", (abs(d) > .05).sum(axis=0), "of", d.size, "components total")
print("max |delta| > .05,.055,.075,.10", [(u, int((step > u).sum()), len(set(e[step > u]))) for u in (.05,.055,.075,.10)])
print("> .05 by task", [(t,int((step[task==int(k)]>.05).sum()),int((task==int(k)).sum())) for k,t in tasks.items()])
print("max delta examples", [(int(e[x]), int(f[x]), float(step[x]), d[x].round(4).tolist()) for x in np.argsort(step)[-3:][::-1]])
def grip_counts(mask):
    g = a[mask, 6]
    closed, opened = g == 0, np.isclose(g, .8)
    return {"zero": int(closed.sum()), "0.8": int(opened.sum()), "intermediate": int((~(closed | opened)).sum())}


print("grip state min/max", q[:,6].min(),q[:,6].max(), "cmd counts",grip_counts(slice(None)))
print("logged vs forward velocity mean abs error by joint", np.mean(abs(d/.05-v),axis=0).round(4))
print("corr logged velocity vs forward finite diff", [round(np.corrcoef(v[:,k],d[:,k]/.05)[0,1],4) for k in range(6)])
home = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
first = np.max(abs(q[f==0,:6]-home),axis=1)
print("start max-component distance to sim HOME_Q p0,p50,p90,p100",np.percentile(first,[0,50,90,100]), "within .005/.02/.05",[(x,int((first<x).sum())) for x in (.005,.02,.05)])
rows = j("curation/participant_selection.json")
for field in ("first_ee_pos", "first_tcp_pos"):
    xyz = np.asarray([p[field] for p in rows if field in p])
    print(field,len(xyz),"range",xyz.min(0),xyz.max(0))
print("all lengths p0,p25,p50,p75,p100",np.percentile([r["frames"] for r in prov],[0,25,50,75,100]))
for t in tasks.values():
    group=[r for r in prov if r["task_id"]==t]
    length=[r["frames"] for r in group]
    print(t,len(group),collections.Counter(r["source_kind"] for r in group),sum(length),np.percentile(length,[0,50,100]))
for kind in ("json","mcap"):
    group=[r for r in prov if r["source_kind"]==kind]
    mask=np.isin(e,[r["episode_index"] for r in group])
    print(kind,"delta overshoot",int((step[mask]>.05).sum()),int(mask.sum()),"episodes",len(set(e[mask & (step>.05)])),"gripper",grip_counts(mask))
ages=np.array([r["resampling"]["maximum_camera_log_age_s"] for r in prov if r["source_kind"]=="mcap"])
print("max camera log age per bag: median/max seconds",np.median(ages),ages.max())
checks=j("validation_report.json")["checks"]
err=[r["max_mean_rgb_error"] for r in checks]
print("publisher validation: images",sum(r["video_samples_checked"] for r in checks),"per-episode max mean RGB errors min/median/p95/max",np.percentile(err,[0,50,95,100]))
stats = j("meta/stats.json")
for key in ("index", "episode_index", "action", "observation.state"):
    print("published meta/stats",key,{name:stats[key][name] for name in ("min","max","count")})
