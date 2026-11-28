# Action semantics — Phase 1 draft

Evidence: contestant pack `8eda78fe605407ff01de3f8d2ab461b2601a3c72`, team policy repo `6ff08bd45d18c0494c948d5803ed4b5b455feec6`, and LeRobot release `39a058fa0a71ab0ae60dbdc14a83bab9e4964551`. Paths and line numbers refer to those checkouts. This is a static trace, not a rollout.

## Two public contest tasks, not three

`reference/contestants/README.md:22`, `reference/contestants/RULES.md` (“Public instruction pools,” “Scoring”), and `reference/contestants/PRACTICE.md:126` identify **`bolt_to_tray`** and **`bolt_and_nut_to_fixture`**. Four additional tasks are hidden and worth 75% of the total score.

1. `engine/rc_engine/assets/tasks/bolt_to_tray.json`: place the **M30×100 bolt** (even seeds, lying/leaning/standing starts) or the **M33 washer** (odd seeds) into the tray, released and at rest.
2. `engine/rc_engine/assets/tasks/bolt_and_nut_to_fixture.json`: insert the **M16×50 small bolt into the 20 mm hole** and seat the **M30 nut in the 51 mm hex pocket**. Either order counts; one goal can earn partial credit. The M24×70 bolt is a decoy; putting it in any hole zeros the repetition.

The released real data's `bolt_to_fixture` and `nut_to_fixture` are *separate* single-goal labels. They do not constitute demonstrations of the combined public scenario, the small-vs-large bolt choice, or its decoy rule.

## Simulator: five distinct signals

| Signal | Representation | Read or written by |
|---|---|---|
| Policy request | Six finite increments in rad/50 ms, one absolute normalized gripper target; single action or ordered chunk of 1–16 | `reference/docs/api.md`, “Response and action limits”; `runner/rc_runner/motion.py:clamp_action` |
| Engine input | Runner-clamped per-step `JointDelta`; malformed response replaced with one zero arm increment and previous gripper target | `runner/rc_runner/episode.py:run_episode` (609–710), `runner/rc_runner/motion.py:hold_action`; `engine/rc_engine/episode.py:EpisodeManager.step`, `engine/rc_engine/schema.py:parse_action/_parse_joint_delta` |
| Persistent engine target | Previous `self.target` plus accepted increment after absolute position limits and common TCP/elbow speed scaling | `engine/rc_engine/tasks/tabletop.py:TabletopEnv.step` (2144–2173), `engine/rc_engine/arm_limits.py:SpeedScaler.scale_step/speeds` |
| Actuator command | Smoothed `q_cmd` plus velocity feed-forward, clamped again to actuator range; absolute gripper actuator control | `engine/rc_engine/tasks/tabletop.py:TabletopEnv._drive` (1756–1778) |
| Measured observation | MuJoCo `qpos`, `qvel`, normalized finger position and TCP pose; not the persistent target | `engine/rc_engine/tasks/tabletop.py:TabletopEnv._obs` (2272–2294); `starter/rc_sdk/rc_sdk/contract.py:observation_error` validates the envelope, not how motion is applied |

**Exact order.** The runner starts from the engine reset's target (observed joint position is a compatibility fallback). `clamp_action` checks the entire response, clips each increment to ±0.05 rad, clips the predicted target per joint (±6.28319 rad, elbow ±2.792526803190927 rad), and clips gripper to [0,1]. In a chunk, the runner prevalidates against sequential predicted targets, sends elements one at a time, and resynchronizes its target with the engine response when provided. Its chunk prepass does not compute Jacobian speed scales. The actual engine applies its own limits from the actual persistent target. The engine HTTP parser also validates finite numbers and clips arm/gripper; a direct Python call to `TabletopEnv.step` bypasses that parser, but `step` itself re-clips the arm increment.

For engine input increment `u`:

1. `d = clip(u, -0.05, +0.05)`.
2. `candidate = clip(target_previous + d, q_min, q_max)`, with limits from the actuator ranges in `engine/rc_engine/assets/ur12e/ur12e.xml:99–104`.
3. Compute translation speed of TCP (`gripperframe`) and elbow (`forearm_link` origin), each `norm(J_position(candidate) @ (candidate - target_previous))/0.05`. If either exceeds **1.5 m/s**, reduce the entire step by the same factor `s = 1.5 / max(v_tcp, v_elbow)`; otherwise `s = 1`. Store `target_previous + s*(candidate - target_previous)`. The Jacobians are evaluated at the *unscaled, position-clipped* candidate, not measured pose and not recomputed after scaling.
4. The feed-forward term uses `qd_des = s*d/0.05` as received by the engine step, **not** `(candidate - target_previous)/0.05`. For each of 10 physics substeps, `q_cmd += (0.005/0.1)*(target - q_cmd)` and the arm control is `clip(q_cmd + (K_v/K_p)*qd_des, q_min, q_max)`. Thus policy increment, applied target increment, smoothed control, and measured displacement are not interchangeable.

**Timing, ordering and gripper.** `TabletopEnv` uses 10 × 5 ms physics substeps = **50 ms / 20 Hz**. `engine/rc_engine/embodiment.py:ARM_JOINTS` is shoulder pan, shoulder lift, elbow, wrist 1, wrist 2, wrist 3; position rad, velocity rad/s. `TabletopEnv.reset/_home` sets target and `q_cmd` to current code `HOME_Q=(-2.932028,-1.278959,-2.076159,-1.365526,1.570474,0.615173307)`, also used by team BC. **The worked HOME_Q example in `reference/docs/api.md` differs from the shipped code**; do not use that example vector to reproduce this checkout. Gripper is an absolute setpoint (0 closed, 1 open), not a delta; the simulated actuator maps it linearly from closed control 255 to open control 0. Measured opening is separately normalized from finger joint position. Safety force/momentum/power limits (150 N, 25 kg·m/s, 300 W) are measured as control-step means and not enforced by default; `RC_SAFETY_STOP=enforce` ends the episode after the first exceeding step (`arm_limits.py:safety_stop_mode/over_limit`, `TabletopEnv._drive/step`). The joint/TCP/elbow limits above are actively enforced regardless. Acceleration and Cartesian workspace limits are not enforced by this policy boundary.

## Team expert and BC

Neither `tools/expert.py` nor `tools/train_bc.py` exists in the contestant pack. The tray JSON mentions `train/experts/bolt_to_tray.py`, which is also absent. Both `tools/` files **do** exist in the separate team policy repo.

- `tools/expert.py:Expert.go` computes IK relative to its internally read `env.target`, clipping the **clean** residual to ±0.045 rad (0.9 × 0.05). `Expert.step` snapshots JPEG-like pre-action current views and measured proprio, records `[dq_clean, grip]` in `buf_act`, and submits `JointDelta(exe, grip)` directly to `env.step`. With `--noise > 0` on noisy steps, `exe = clip(dq_clean + Normal(0,noise)*0.05, -0.05, 0.05)`; holds do not request noise. Without noise the clean request and the submitted increment coincide (apart from float32 serialization of the stored label); position/speed limits still may change what the target actually achieves. The expert reads the resulting `env.target` for the next IK step. `main/flush` exports `imgs, props, acts, eps, instr`, not both versions of the action, next state, complete timestamps or final outcomes. Default `--keep success` keeps successful takes, and `--keep all` additionally keeps partial-credit takes, not every failure. Static presence does not verify rollout coverage or success rates.
- `tools/train_bc.py:load/main` concatenates NPZs and offsets episode IDs, builds 16-step future-label chunks using only the same episode, pads beyond terminal with zero arm deltas and last gripper, and divides only the six arm targets by `MAX_STEP=0.05`. It **does not clip or convert** those training labels. It subtracts `HOME_Q` from measured proprio, adds instruction keyword features, and uses Smooth L1 for normalized arm targets plus 0.5× grip BCE on logits `4*prediction−2`. `policy/bc.py:BCPolicy.act` reverses normalization after clipping predicted normalized arm values to [−1,1], thresholds gripper at 0.5 to return 0 or 1, and emits the leading `exec_steps` (default 4). Existing binaries/weights were not evaluated.

## Real dataset labels and how to use them

| Representation | Definition | Use |
|---|---|---|
| Converted measured state | `observation.state[:6]` = measured joint positions at row t; `[6]` = measured opening | Observation, not an action |
| Converted arm action | `action[:6]` = **next measured absolute** joint positions. Checked against next recorded row wherever available; terminal target from final source observation not retained as a row. | Not a valid policy increment |
| Converted gripper action | `action[6]` = current source gripper target; raw JSON field `gripper_command` or latest-prior MCAP finger command converted by `clip(1−finger_rad/0.695,0,1)` | Preserve as an absolute target separately from measured opening; validate mechanical/domain correspondence before remapping |
| `real_displacement_proxy` | Same-episode `q_measured[t+1]−q_measured[t]`; clip at ±0.05 if producing a contract-shaped experiment | Safe as explicitly named proxy, not verified command; default to independently checked nonterminal pairs or annotate terminal source evidence |
| `sim_command` | Exact issued simulator increment and gripper target at observation t, before engine physics; tag already-clamped runner actions distinctly when relevant | Preferred command supervision; existing no-noise expert clean labels have requested-command semantics but are not an independently logged action stream |
| `real_reconstructed_command` | Only a verified command representation with source time/order, units, and known mapping from raw ROS controller targets to the competition's target-relative increments | **Not available yet**; don't call differences of feedback or controller reference original commands |

Source: dataset `scripts/convert_to_lerobot.py:opening/json_samples/bag_samples/main`, `scripts/validate_conversion.py`, and [measured verification](action_audit_results.md). The trajectory command topic in a sampled MCAP records published controller input but not necessarily the originating policy action; see [MCAP feasibility](action_audit_results.md#phase-3-read-only-feasibility). Keep source, clean intended label, executed command and measured result separate in any future export. No hidden simulator state is needed or permitted as judged policy input.
