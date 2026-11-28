# Tray localisation and pickup tolerance

**Episode-specific tripod extrinsics explain the 22.8 mm bolt and 31.3 mm washer errors with exact pixels.** Once the camera pose is known, landmark prediction dominates the original localiser's error. Additional independent scenes improved a matched landmark model, but its live-input estimates on recorded approaches still exceed the frozen controller's measured tolerance. We deferred the modular controller rollout.

All comparisons use the accepted ten-episode training split and the same eight development starts on engine `a4979fc`. Approach ends just before the expert's first close command. Distance is Euclidean 3D error in millimetres. Each part mean weights its four development episodes equally. No final evaluation seeds were used.

## Calibration on identical pixels

For each approach tick, project the object's body origin with the actual fixed side cameras once. Feed those same continuous points to the same equal-weight ray intersection under five calibrations. The actual and hybrid rigs are privileged scoring diagnostics. The RGB fit registers bench texture at reset using the perception team's training reference bank and PnP, then holds the side rig fixed for the episode. Its online inputs are the two side RGB images at 256×144 and observed joints. The bank was built offline on separate practice seeds 50300–50309. This experiment used the bank privately. The rules permit team-collected sim data.

| Side rig | Object error, bolt / washer (mm) | Relative error with kinematic pads (mm) | Stereo reprojection residual (native px) |
|---|---:|---:|---:|
| Published nominal | 22.79 / 31.30 | 22.81 / 31.30 | 6.38 / 6.05 |
| Actual translation only | 15.80 / 20.98 | 15.81 / 20.98 | 4.33 / 5.14 |
| Actual rotation only | 12.58 / 19.41 | 12.60 / 19.42 | 3.12 / 1.53 |
| Actual translation and rotation | <0.00005 / <0.00005 | 0.047 / 0.047 | <0.00002 / <0.00002 |
| RGB bench fit | 7.66 / 6.10 | 7.64 / 6.11 | 0.16 / 0.61 |

Reprojection residual measures distance from the reconstructed 3D point projected back into each camera to the supplied pixel. Projecting the **known object** with the nominal rig misses by 10.50 / 10.75 native pixels. A small stereo residual can coexist with a biased 3D estimate. RGB registration found 11–22 left and 23–67 right inliers across the eight starts.

- **Intrinsics and resizing.** Both side cameras have 54.9° vertical FOV, square pixels and native 640×360 frames. The corresponding focal lengths are 346.515 px at native resolution, 138.606 at 256×144 and 51.977 at 96×54. A continuous pixel-centre coordinate `u` maps to `(u + 0.5) / width` in the heatmap's normalized edge convention. At width `W'` its pixel-centre coordinate is that fraction times `W'` minus 0.5. Height follows the same rule. Bilinear resizing preserves the aspect ratio. Rounding the labels to the nearest pixel centre before oracle triangulation gave 1.39 / 0.65 mm at native resolution and 7.18 / 7.34 mm at 96×54. Exact subpixel labels do not incur this rounding.
- **Frames and extrinsics.** MuJoCo camera axes are +x right, +y up, −z forward. OpenCV uses +y down and +z forward. The base origin is 0.187 m above world z=0. Both camera centres and objects must be expressed in the same frame. The public profile perturbs fixed tripods by up to ±15 mm per position component and ±1.5° per rotation-vector component. Measured translation norms were 7.72–19.75 mm and rotation angles were 0.34–2.11° across 16 side poses. FOV stayed fixed. Wrist pose plays no role in this two-view reconstruction.
- **Independent verification.** OpenCV homogeneous triangulation with native pixel-centre matrices reconstructed the same labels with at most 0.000041 mm error. Isolated MuJoCo fiducials at the actual reset body origins in both native views differed from their projections by 0.100 px on average and at most 0.183 px across 16 renders. The pad kinematics contributed 0.047 mm during approach.
- **Learned pixels.** With the original frozen object-and-pad heatmaps, object error was 71.42 / 57.34 mm under nominal calibration, 69.79 / 32.93 mm under RGB calibration and 70.10 / 30.28 mm under true calibration. All 440 approach positions reconstructed. Correcting the rig helped washers substantially. Bolt landmark errors persisted with the exact cameras.

## Controlled washer position error

At every four-action replan, add one persistent signed world-axis offset to the true object XYZ, then run the original private BC network and production motion guard. Joint state, end-effector state, instruction, true object quaternion, true goal pose, physics and gripper semantics follow the original rollout. This changes the controller input only. Each nonzero row covers ±x, ±y and ±z on each start. All 196 runs used enforced protective stops and the original 0.5 m/s flange cap. Zero-offset runs matched every previously recorded rollout metric. Stable pickup requires both pads in contact, gripper commanded closed and lift ≥30 mm for three consecutive ticks.

| Bias (mm) | Stable pickup | 82001 | 82003 | 82005 | 82007 | Official successes | Protective stops |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4/4 | 1 | 1 | 1 | 1 | 0 | 4 |
| 0.1 | 21/24 | 6 | 3 | 6 | 6 | 0 | 21 |
| 0.25 | 21/24 | 6 | 3 | 6 | 6 | 0 | 23 |
| 0.5 | 21/24 | 6 | 3 | 6 | 6 | 0 | 22 |
| 1 | 21/24 | 6 | 3 | 6 | 6 | 0 | 23 |
| 2 | 21/24 | 6 | 3 | 6 | 6 | 0 | 21 |
| 5 | 20/24 | 6 | 2 | 6 | 6 | 0 | 20 |
| 10 | 18/24 | 5 | 4 | 4 | 5 | 1 | 22 |
| 20 | 15/24 | 3 | 3 | 4 | 5 | 1 | 20 |

Three starts retained pickup in every tested direction through 5 mm and lost at least one direction at 10 mm. Seed 82003 missed with −x, +x and +y at 0.1 mm. **No tested positive radius preserved pickup in all four starts and directions.** Five millimetres is a useful comparison for the three less sensitive starts. A mean position error alone cannot predict pickup, and these repeated measurements on four starts do not establish a population success rate. [All 196 direction-specific outcomes](washer_position_tolerance.csv)

## Additional independent scenes

We reused six version-2 shards from the perception team's completed 10,000-scene collection. We retained 590 frames from 75 training scenes with a unique visible bolt or washer of the labelled class, covering all four rooms and lying, leaning and standing bolts. The team's episode-hash holdout was excluded. Each training view contributes labels only for unique classes with a visible, in-frame body origin. We verified that the labelled centres equal the stored body origins. Pose, camera truth and visibility provide supervision only. The original ten demonstrations remain the BC training split. [Perception coordination](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/pull/9#issuecomment-7244859242) · [Scripted-expert coordination](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/pull/10#issuecomment-7244859236)

Both matched models use the same 58,306-parameter convolutional trunk and two-class landmark head at 96×54. The public instruction selects the bolt or washer channel. This differs from the earlier object-and-pad head. Both fits start at seed 0 and use 600 AdamW updates, batch 16, initial LR 0.001, cosine decay to 0.00005 and weight decay 0.0001. Eight pilot examples in every update match across arms. The other eight draw from either the pilot or the independent scenes. No action model was trained.

| Training images | Approach landmark error (96×54 px), bolt / washer | Approach 3D error, nominal rig (mm) | Approach 3D error, RGB rig (mm) | Reset 3D error, RGB rig (mm) |
|---|---:|---:|---:|---:|
| Ten-demo pilot | 5.92 / 5.52 | 89.13 / 123.93 | 91.96 / 105.23 | 75.85 / 35.60 |
| Pilot + 75 scenes | 2.20 / 1.36 | 44.58 / 60.63 | 34.56 / 36.30 | 22.56 / 5.08 |

| Washer seed | Mixed fit at reset (mm) | Mean approach (mm) | Worst approach (mm) | Approach ticks within 5 mm |
|---:|---:|---:|---:|---:|
| 82001 | 2.72 | 90.53 | 252.87 | 34/56 |
| 82003 | 3.68 | 4.05 | 8.70 | 45/58 |
| 82005 | 4.84 | 4.43 | 10.21 | 46/55 |
| 82007 | 9.09 | 46.20 | 213.30 | 0/55 |

All 224 washer approach estimates were finite under RGB calibration. **125/224 were within 5 mm and 0/224 within 1 mm.** The matched comparison supports a benefit from independent scenes at this training seed. Compared with the original calibrated object-and-pad localiser, the mixed model improved bolts and gave slightly higher washer error. The four-start controller baseline was 4/4 pickups and 0/4 official successes. The visual estimates failed the tolerance comparison before integration. A visual-position rollout was therefore deferred. Replacing XYZ alone would still leave true object orientation and true goal pose in that controller, keeping the pipeline diagnostic-only.

## Reproduction

Use the [pilot environment and private volume](clean_bc_pilot.md#reproduction), OpenCV 4.10, the cached spatial labels and the two prepared RGB resolutions. Set `PERCEPTION` to a separate checkout of PR #9 at `3b0e5cf80409d214b1f66f85aff07a70acc60723`. The bench bank is at `perception-v1/a4979fc-pilot-r2/weights/bench_calibration.safetensors`. Copy the six shards listed in the private pilot's `team-scenes/selection.json` from `perception-v1/a4979fc-scenes-01aea73/` into `$SCENES` by basename, with that selection file beside them. `BENCH` is the directory containing the bank. Run from the PR #8 checkout using fresh output directories.

```sh
export RC_SAFETY_STOP=enforce MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
mkdir -p "$WORK"
PYTHONPATH="$PERCEPTION:$PYTHONPATH" python tools/independent_bc/estimate_bench_rig.py \
  --weights "$BENCH" "$PILOT"/input256/820*.npz > "$WORK/bench.json"
python -m tools.independent_bc.calibration_audit --root "$PILOT" --bench "$WORK/bench.json" --out "$WORK/audit.csv"
for seed in 82001 82003 82005 82007; do
  python -m tools.independent_bc.position_tolerance --weights "$PILOT/fit/privileged" \
    "$PILOT/dev/$seed.npz" --mm 0 0.1 0.25 0.5 1 2 5 10 20 > "$WORK/$seed.jsonl"
done
python -m tools.independent_bc.scene_localisation --root "$PILOT" --bench "$WORK/bench.json" --out "$WORK/pilot"
python -m tools.independent_bc.scene_localisation --root "$PILOT" --bench "$WORK/bench.json" --out "$WORK/mixed" --scenes "$SCENES"
```

The private pilot prefix contains `geometry/` (per-seed camera comparisons, bench estimates and raster measurements), `tolerance/` (all rollout metrics), and `scene-pilot/` and `scene-mixed/` (per-start errors and private landmark weights). The frozen private controller SHA-256 was `7f9ee7f5ee2c6e005ae56b126a75fcf5a651400c35426361fc8595201f6a51b1`.
