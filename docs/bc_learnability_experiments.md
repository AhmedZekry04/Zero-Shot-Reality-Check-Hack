# BC learnability on verified tray trajectories

The first experiment below used historical traces. The [clean pilot](clean_bc_pilot.md) uses the confirmed 81000–81999 collection and 82000–82099 development allocations.

**Both visual and privileged BC learned to pick up the training bolt from exact commands. Neither completed a live episode.** With the weights frozen, feeding either model the expert's recorded observations every four ticks restored official success on that bolt. Both models missed pickup on all three held-out starts, including a second bolt.

**Recommendation.** Keep the guarded expert command as the reference arm label. Prioritize closed-loop recovery and coverage of approach states before investing in a larger visual encoder. The controlled input substitution identifies a failure under learner-induced states on the training bolt. The immediate failures on unseen starts also implicate generalization across initial conditions. Four selected trajectories cannot rank these mechanisms across the competition.

## Data and oracle

The existing DART dataset uses expert revision `305d632` and excludes leaning and on-edge starts. We selected the two lowest available seeds and then the next available washer and bolt as additional held-out tests. Original collection used the engine's measure mode. Every replay and learned rollout here used the supplied a4979fc engine, the public reset profile, 20 Hz control and enforced protective stops. The inputs and checkpoints are indexed in the [replay manifest](independent_bc_replay_manifest.json) and [rollout results](independent_bc_rollouts.json).

| Action sequence | Stable pickup | Official success within recorded steps | Joint trajectory RMSE | Force stops |
|---|---:|---:|---:|---:|
| Original expert, as reproduced by exact submitted commands | 4/4 | 4/4 | 0 on all 735 ticks | 0 |
| Measured joint differences, identical absolute gripper commands | 4/4 | 2/4 | 11.12–17.17 mrad | 0 |
| Exact commands passed through the serving motion guard, four at a time | 4/4 | 3/4 | 2.89–121.32 mrad | 0 |

Exact replay matched every physics hash, post-action state, previous target, applied target increment and score. Measured replay exceeded 61 mrad peak joint error on one bolt. Both measured sequences that ran out of commands had reached the goal at least once. The guarded oracle also ran out on bolt 50004. No extension or recovery steps were appended. Every oracle had zero runner clamps and zero engine speed-scaled steps.

## Single-episode fit

Train on all 169 pre-action observations of bolt 50004. Use washer 50005 for a teacher-forced cross-episode error and seeds 50005, 50007 and 50008 for held-out rollouts. Only the training episode contributed gradients or privileged normalization statistics. The legacy traces have 1.5 mrad nominal DART noise on transit moves. Command supervision uses the exact **executed** command, including noise, so the target sequence reproduces the trajectory. The measured arm label uses the corresponding actual post-minus-pre joint displacement. Both retain the same absolute gripper target.

During hash-verified replay we reconstructed the 640×360 native views, encoded the engine's quality-90 JPEGs and decoded and resized them exactly as in serving. The visual network is the existing BCNet at 96×54. It receives three views, home-relative joint positions, measured gripper opening and the six instruction keywords. The simulator-only MLP receives the same proprioceptive and instruction features plus joint velocities, end-effector pose and the true object and target poses. Its two 256-unit hidden layers use SiLU. Neither fit uses phase, time index or real data.

Both visual runs use identical initialization, sample order, 1,000 AdamW updates, batch 32, the shared one-cycle schedule, 16-step chunk targets, the shared arm/grip losses, and no augmentation. All three fits ran on CPU. The guard uses a 0.50 m/s cap, and four actions execute per prediction. Errors below describe the first predicted action at every recorded observation, before the serving guard, against each model's own label.

| Model and arm label | Train arm MAE / RMSE (mrad) | Train grip accuracy | Held-out washer arm MAE / RMSE (mrad) | Held-out grip accuracy |
|---|---:|---:|---:|---:|
| Visual, executed command | 2.03 / 3.74 | 98.2% | 6.41 / 8.63 | 74.7% |
| Visual, measured difference | 1.67 / 2.74 | 98.2% | 6.85 / 9.07 | 77.9% |
| Privileged, executed command | 1.07 / 1.84 | 100% | 40.20 / 43.97 | 40.5% |

## Control on the training start

Ticks are zero-based. Grasp requires both pad contacts while commanding closure. Stable pickup requires three consecutive such ticks at least 3 cm above the initial object height. Transport requires grasp within 5 cm horizontally of the seated target after stable pickup. Placement records whether the engine goal became true after pickup. Official success additionally requires the engine's success hold.

| Policy on 50004 | Closest pad midpoint (mm) | Close / grasp / stable tick | Max lift (cm) | Transport / placement | Score and termination |
|---|---:|---|---:|---|---|
| Exact oracle | 8.3 | 63 / 68 / 84 | 17.1 | yes / yes | 103.28, success |
| Historical visual BC, 1,035 training episodes | 120.2 | — / — / — | <0.01 | undefined | 0, force stop |
| Visual, executed command | 4.0 | 63 / 68 / 75 | 17.9 | yes / no | 3.76, force stop |
| Visual, measured difference | 26.9 | 64 / — / — | <0.01 | undefined | 0, force stop |
| Privileged, executed command | 0.5 | 62 / 67 / 76 | 17.4 | no / no | 2.33, force stop |

**Recorded-input intervention.** Keep the simulated plant live, use the same trained weights, chunk cadence and guard, and replace only the predictor's observation with the recorded expert observation for that tick. Both command-supervised models completed the training bolt with score 103.28. The measured-label model also regained stable pickup, transport and a momentary placement, with score 4.29 when the trace ended. This shows that action fitting can be sufficient on the expert trajectory while errors compound when the predictor consumes its own rollout. The privileged model has access to more state variables and a different encoder, so the model comparison alone cannot quantify the cost of vision.

**Execution horizon.** On the same training bolt, we changed only the number of actions executed per prediction from four to one. With the same visual command weights, stable pickup moved from tick 75 to 120, lift fell from 17.9 to 10.6 cm, and the rollout missed transport and stopped at 2.81. Privileged BC lost pickup and stopped at zero. Measured-label visual BC again missed grasp and stopped at zero. Reproduce this by setting `exec_steps` to 1 in a copy of each checkpoint configuration and running the same live evaluation on seed 50004.

## Held-out starts and earliest divergence

All three new checkpoints scored zero on all three held-out starts. The visual models both commanded closure at tick 0 on every held-out start. The expert first closed at 67, 71 and 72. Both visual models exceeded 1° maximum joint error at ticks 2, 0 and 3 respectively, during approach. The privileged model exceeded 1° on the first action for all three, without a single close command. This includes a bolt with a different initial layout and phrasing.

The historical BC checkpoint exceeded 1° during approach at tick 2 on all four starts, achieved zero grasps, and ended in four force stops. Closest pad-midpoint distances were 10.2–16.0 cm. Its larger, differently sourced training run provides context for the failure mode. The label comparison above uses only the matched single-episode fits. Per-episode stops, clamp counts, closure, contact, lift, conditional transport and placement, score and termination are in the [rollout results](independent_bc_rollouts.json).

## Reproduction and clean collection

Run from the policy repo with `PACK` pointing at the extracted a4979fc contestant pack. The in-process evaluations exercise the real runner clamp, engine parser and deterministic simulator. They measure simulated control outcomes and omit HTTP latency and submission scoring deadlines.

```sh
export PYTHONPATH="$PWD:$PWD/rc_sdk:$PACK/engine:$PACK/runner"
export RC_SAFETY_STOP=enforce MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
# TRACE holds the original private NPZs named in the replay manifest.
python -m tools.independent_bc.replay --guarded "$TRACE"/*.npz
python -m tools.independent_bc.prepare "$TRACE/50004.npz" "$TRACE/50005.npz" --out "$WORK/input"
for model in visual-command visual-measured privileged-command; do
    python -m tools.independent_bc.train --kind "${model%-*}" --label "${model#*-}" \
        --train "$WORK/input/50004.npz" --heldout "$WORK/input/50005.npz" --out "$WORK/$model"
done
RC_WEIGHTS_DIR="$WORK/visual-command" python -m tools.independent_bc.evaluate_visual "$TRACE"/*.npz
python -m tools.independent_bc.evaluate_privileged --weights "$WORK/privileged-command" "$TRACE"/*.npz
python -m tools.independent_bc.teacher_rollout --weights "$WORK/visual-command" \
    --prepared "$WORK/input/50004.npz" "$TRACE/50004.npz"
```

The new collector pins the shared safe-path expert from RL-ground-zero at `03c624c`, disables DART and retains every native RGB triplet on successful attempts. Its JSONL receipts include unsuccessful attempts. The acceptance check rerenders every pre-action triplet and the goal views on the same renderer, verifies privileged geometry, measured-state continuity, clean/executed equality, target increments and the exact oracle. Run each split in its own directory using the team's agreed allocation.

```sh
git show 03c624c:policy/skills.py > "$WORK/pinned_skills.py"
python -m tools.independent_bc.collect --expert "$WORK/pinned_skills.py" --out "$WORK/pilot" --seeds $PILOT_SEEDS
python -m tools.independent_bc.accept --seed-range "$FIRST" "$LAST" "$WORK/pilot"/*.npz > "$WORK/pilot-manifest.json"
python -m tools.independent_bc.replay "$WORK/pilot"/*.npz
```

The three historical diagnostic checkpoints are on the private team volume under the paths and SHA-256 hashes in the rollout results. The subsequent clean pilot uses the serving guard inside expert collection and retains its proposal and dispatched values separately.
