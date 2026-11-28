# What BCNet sees and uses during approach

Both frozen H100 checkpoints respond to the images. Their first-step response to a changed bolt position pointed the wrong way in six of six reset pairs at 96×54 and five of six at 256×144. Washer responses were more often directionally correct. Across unseen approaches, neither linear nor nonlinear readouts of the frozen visual features matched the position accuracy of a seven-input proprioceptive MLP. Direct spatial supervision helped, but the supervised localiser still had higher average 3D error than that MLP on both parts.

All experiments used the [accepted ten-demo split](independent_bc_clean_pilot.json), with 1,775 training ticks and 1,329 ticks on eight disjoint development starts, four per kind. Approach comprises the 440 development observations strictly before the first expert closure. We report mean per-episode errors so long episodes carry no extra weight. The action checkpoints are the two [matched H100 fits](clean_bc_pilot.md#matched-h100-resolution-experiment). All substitutions and readouts are offline. Exact replay under enforced protective stops supplied scoring labels.

## Measured architecture

Forward hooks traced both loaded checkpoints through a batch of one camera triplet. Each row below gives the output per view until fusion. The three views share convolution weights and run as a batch of three.

| Stage | 96×54 input | 256×144 input |
|---|---:|---:|
| Split nine channels into wrist, left, right RGB | 3×54×96 | 3×144×256 |
| 5×5 convolution, stride 2, padding 2 | 32×27×48 | 32×72×128 |
| 3×3 convolution, stride 1, padding 1 | 64×27×48 | 64×72×128 |
| 3×3 convolution, stride 1, padding 1 | 64×27×48 | 64×72×128 |
| 1×1 keypoint convolution, stride 1 | 32×27×48 | 32×72×128 |
| Spatial softmax, expected x and y per keypoint map | 64 | 64 |
| Spatial mean of each of the 64 trunk channels | 64 | 64 |
| Concatenate keypoint coordinates and channel means | 128 | 128 |
| Add learned per-camera embeddings and concatenate in camera order | 384 | 384 |
| Append six joint offsets, gripper opening and six instruction indicators | 397 | 397 |
| Two linear layers with SiLU, then action output | 512 → 512 → 112 | 512 → 512 → 112 |
| Reshape to 16 actions × (six joint deltas + gripper) | 16×7 | 16×7 |

Each trunk convolution is followed by eight-group GroupNorm and SiLU. The first stride halves each spatial dimension. Both following convolutions preserve the grid. The main compression occurs at aggregation. The channel means discard location, while each spatial softmax keeps only its first moment on normalized coordinates. Two separated activations can give the same expected location as one activation between them. Increasing each view from 1,296 to 9,216 trunk locations leaves the same 128-value representation. Camera identity survives fusion through the embeddings and fixed ordering. Cross-view geometry must be learned in the head.

## Does changing the image change the right action?

For each development observation, we kept its actual 13 nonvisual inputs and tested its correct triplet, a same-kind donor triplet, and constant gray (RGB 128 in all cameras). Each other same-kind episode served once as donor. Within each donor we matched the broad expert phase, then chose the tick with closest six-joint posture. All 1,329 observations had matches. The three views always came from one donor tick. Replaying the action head with cached fused features reproduced full-network outputs, and the correct-image arm errors agreed with the original evaluation to within 0.001 mrad per seed.

The table measures first-action arm MAE against the expert's pre-guard proposal, mean absolute change from the correct-image prediction, and change in binary gripper command. Values within each cell follow **correct / shuffled / gray** order. Each source episode and its three donors receive equal weight.

| Input, subset | Arm MAE (mrad) | Arm change (mrad) | Grip flip (%) | Grip accuracy (%) |
|---|---|---|---|---|
| 96×54, all | 5.78 / 5.87 / 14.04 | 0 / 4.24 / 11.31 | 0 / 6.2 / 26.8 | 94.2 / 94.3 / 67.9 |
| 256×144, all | 5.95 / 5.90 / 9.43 | 0 / 4.38 / 8.79 | 0 / 7.0 / 7.6 | 92.6 / 92.6 / 91.2 |
| 96×54, approach | 5.83 / 5.73 / 11.89 | 0 / 3.57 / 8.81 | 0 / 9.3 / 73.8 | 92.7 / 93.2 / 18.9 |
| 256×144, approach | 6.01 / 5.82 / 7.18 | 0 / 3.15 / 3.07 | 0 / 12.5 / 8.7 | 91.3 / 90.4 / 100 |

At reset, all same-kind pairs had **identical nonvisual policy inputs**. For each unique pair we mapped the difference in predicted arm commands through the common pad-midpoint position Jacobian and compared its XY direction with the change in object XY. The expert column applies the same test to the exact proposals. This measures the local direction of the commanded change. It does not simulate the guard or servo. Medians summarize the six pairs per kind.

| Input, part | Target shift (mm) | Predicted XY shift (mm) | Positive alignment | Median cosine | Expert positive / median cosine |
|---|---:|---:|---:|---:|---:|
| 96×54, bolt | 61.3 | 3.89 | 0/6 | −0.66 | 6/6 · 0.75 |
| 256×144, bolt | 61.3 | 2.87 | 1/6 | −0.57 | 6/6 · 0.75 |
| 96×54, washer | 83.5 | 2.87 | 5/6 | 0.65 | 6/6 · 0.99 |
| 256×144, washer | 83.5 | 3.01 | 4/6 | 0.64 | 6/6 · 0.99 |

The gray intervention establishes image dependence, especially for the lower-resolution gripper head. Correct triplets gave little aggregate arm-error advantage over realistic shuffles. Reset alignment gives stronger evidence of a part-specific difference in how the policies use scene changes. The six pairs reuse four scenes, and full-triplet swaps also change scene appearance and sometimes bolt orientation. These comparisons cannot isolate the causal effect of object pixels alone.

## Can the frozen features locate the part?

The target was the world-axis XYZ vector **from the midpoint of the two finger pads to the object body origin**, measured before each action in millimetres. We reconstructed the pads by exact replay, verified every post-action physics hash, and checked each object's pre-action position against its annotation. Probe inputs were allowlisted to the 384 fused RGB features, the first seven policy proprioceptive values, or their concatenation. Instructions, IDs, phase, time, pose, relative-position labels and simulator state beyond the seven observations were excluded from every probe input.

The linear probe used ridge regression. A robustness check selected its penalty separately per feature set by leaving out each of the ten training episodes in turn and minimizing mean episode error across all phases (candidate penalties 0.1, 10, 100, 1,000 and 10,000). The table uses this training-selected linear probe. The raw results also include the initial fixed-penalty fit at 10. The MLP used one 64-unit SiLU hidden layer, 600 AdamW updates, batch 128, learning rate 0.001, weight decay 0.001 and seed 0. Feature and target normalization used training rows only. Random encoders used BCNet's seed-0 initialization, the same extraction point, and no updates.

Each cell gives **bolt / washer** mean Euclidean position error in mm, averaged across four development episodes of each kind. Lower is better.

| Features | Approach, linear | Approach, MLP | Full episode, linear | Full episode, MLP |
|---|---:|---:|---:|---:|
| Proprioception | 60.8 / 59.5 | **38.2 / 30.5** | 50.8 / 50.1 | **22.9 / 22.0** |
| Frozen 96×54 | 99.3 / 121.3 | 177.8 / 148.0 | 78.8 / 66.9 | 125.6 / 102.8 |
| Frozen 96×54 + proprioception | 73.5 / 87.1 | 186.0 / 126.8 | 58.7 / 57.9 | 130.0 / 79.7 |
| Frozen 256×144 | 122.6 / 135.3 | 195.8 / 130.9 | 94.8 / 81.2 | 146.3 / 92.3 |
| Frozen 256×144 + proprioception | 104.4 / 93.6 | 146.4 / 113.9 | 91.4 / 79.7 | 97.1 / 62.1 |
| Random 96×54 | 120.9 / 129.4 | 129.7 / 112.0 | 86.0 / 77.6 | 116.6 / 86.9 |
| Random 96×54 + proprioception | 108.2 / 117.7 | 116.4 / 119.5 | 76.8 / 70.9 | 93.1 / 92.3 |
| Random 256×144 | 124.2 / 132.0 | 200.1 / 121.7 | 92.2 / 84.3 | 180.4 / 109.8 |
| Random 256×144 + proprioception | 106.5 / 70.9 | 123.2 / 74.2 | 95.7 / 66.2 | 100.2 / 65.1 |

The frozen 96×54 + proprioception MLP fitted training approaches to 10.4 / 10.3 mm, versus 186.0 / 126.8 mm on development. At reset its development error was 294.2 / 214.0 mm, versus 41.9 / 50.9 mm for proprioception alone. Robot posture carries information about progress along these expert paths. At reset it gives a constant prediction, so its score measures the spread around a learned prior. A few learned linear readouts improved on the random controls. The tested readouts nevertheless found no transferable position advantage over proprioception on either part. Ten independent training scenes limit any claim about what an ideal decoder could recover.

## Supervised localisation at 96×54

We trained a 58,306-parameter localiser from scratch on the same ten episodes. It applies BCNet's convolutional trunk to the left and right RGB views and predicts two heatmaps per view, one for the object body origin and one for the pad midpoint. Labels were annotated 3D points projected into the actual fixed side cameras. Only in-frame points contributed to the subpixel heatmap loss. This mask measures field of view, including points that may be occluded. Training used 600 AdamW steps with batch 16, seed 0, learning rate 0.001 decaying to 0.00005 and weight decay 0.0001.

For observation-only inference, local heatmap peaks were triangulated with the published nominal side-camera rig. The RGB-only variant reconstructs both landmarks. In the RGB + robot-kinematics variant, observed joint angles determine the palm transform, while a quadratic in observed opening gives the local pad offset fitted on training labels. No per-episode camera calibration, segmentation or true pose enters either predictor. All 1,329 development ticks produced finite estimates.

| Method | Approach error (mm), bolt / washer | Reset error (mm), bolt / washer | Full episode error (mm), bolt / washer |
|---|---:|---:|---:|
| RGB heatmaps for object and pads | 152.2 / 210.6 | 416.8 / 886.5 | 91.6 / 97.7 |
| RGB object heatmap + robot kinematics | 71.4 / 57.3 | 63.9 / 64.3 | 68.8 / 53.1 |
| Scoring reference using exact object pixels + robot kinematics | 22.8 / 31.3 | 22.8 / 31.3 | 19.2 / 27.4 |

During approach the per-view object centre error averaged **4.65 / 1.22 pixels** for bolts / washers on in-frame labels. At reset the pad centre was outside both side images on all eight starts. Kinematics reduced pad error during approach to 0.05 mm on each part. Most remaining error in that variant comes from locating the object and triangulating with nominal calibration. Even exact object pixels retain a 22.8 / 31.3 mm approach error with that rig. The kinematics-assisted localiser beat the proprioception-only MLP on three of eight starts. Bolt 82002 had 186.1 mm approach error and 11.7 pixels of object error, while bolt 82006 achieved 21.4 mm and 1.6 pixels.

**Decision.** Defer an auxiliary BC loss. The pilot shows image sensitivity and some washer-direction information, but increasing resolution and decoding the frozen features both failed to improve unseen approach. Spatial supervision made the target more readable, particularly for washers, without establishing reliable 3D localisation. The next comparison should test image-based camera calibration and bolt landmark detection against these same per-seed baselines before coupling the spatial target to action training.

## Reproduction and private artifacts

The [calibration audit, washer tolerance sweep and independent-scene comparison](bc_calibration_and_tolerance.md) quantify the camera and landmark errors separately.

Use the pinned environment and private pilot prefix from the [clean-pilot report](clean_bc_pilot.md#reproduction). `PILOT` contains the accepted native splits, both prepared image resolutions and the H100 checkpoints. Use a fresh `WORK` directory.

```sh
export RC_SAFETY_STOP=enforce MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python -m tools.independent_bc.spatial_inputs --root "$PILOT" --manifest docs/independent_bc_clean_pilot.json --out "$WORK/features"
python -m tools.independent_bc.spatial_sensitivity --cache "$WORK/features" --weights "$PILOT/h100" --out "$WORK/sensitivity"
python -m tools.independent_bc.spatial_probes --cache "$WORK/features" --out "$WORK/probes.csv"
python -m tools.independent_bc.spatial_localiser --root "$PILOT" --cache "$WORK/features" --out "$WORK/localisation"
```

Under the private volume prefix `independent-bc/clean-pilot-v1`, `spatial1/architecture.json` contains the measured shapes and H100 checkpoint hashes. `spatial-sensitivity1/` contains per-donor and reset-direction metrics. `meta/spatial_probes_cv.csv` contains per-episode train and development errors for all three readouts. `localiser1-fk/localisation.csv` contains per-episode localisation metrics. The diagnostic heatmap weights are private under `localiser1/`. These experiments did not change the serving policy or its motion guard.
