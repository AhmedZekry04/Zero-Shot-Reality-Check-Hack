# Generated action audit tables

**PASS:** 22,410 finite rows, 90 episodes, 22,320 exact next-position matches; 310 source-derived proxy overshoots in 39 episodes.

Within-episode output gap min/max: 0.049999237/0.050001144 s; max deviation from 0.05 s 1.14e-06 s. Terminal rows: 90.

## Row alignment by offset

| k in action[t] == state[t+k] | Exact (all six) | Valid pairs |
| --- | --- | --- |
| -1 | 0 | 22320 |
| 0 | 0 | 22410 |
| 1 | 22320 | 22320 |
| 2 | 0 | 22230 |

## Per-task clamp counts

| Task | Episodes | Rows | Verified pairs | Verified >50 mrad | Verified rate | Terminal >50 mrad | All-row proxy >50 mrad | Episodes with overshoot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 90 | 22410 | 22320 | 310 | 1.389% | 0 | 310 | 39 |
| bolt_to_tray | 47 | 11548 | 11501 | 43 | 0.374% | 0 | 43 | 9 |
| nut_to_fixture | 25 | 5616 | 5591 | 48 | 0.859% | 0 | 48 | 14 |
| bolt_to_fixture | 18 | 5246 | 5228 | 219 | 4.189% | 0 | 219 | 16 |

## Per-joint verified displacements (mrad)

| Task | Joint | Min | Max | Signed mean | p50 abs | p95 abs | p99 abs | Abs >50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | shoulder_pan | -23.719 | 23.849 | 0.188 | 0.063 | 10.805 | 17.641 | 0 |
| All | shoulder_lift | -32.784 | 35.598 | -0.876 | 4.642 | 22.110 | 27.427 | 0 |
| All | elbow | -20.786 | 22.180 | -0.051 | 0.302 | 9.230 | 15.041 | 0 |
| All | wrist_1 | -81.178 | 58.283 | 1.096 | 0.089 | 27.949 | 42.926 | 96 |
| All | wrist_2 | -62.372 | 51.497 | -0.001 | 0.031 | 16.960 | 34.657 | 10 |
| All | wrist_3 | -68.992 | 74.074 | 0.538 | 0.031 | 37.115 | 49.886 | 208 |
| bolt_to_tray | shoulder_pan | -21.105 | 23.442 | 0.562 | 0.056 | 8.326 | 16.701 | 0 |
| bolt_to_tray | shoulder_lift | -30.860 | 30.458 | -0.649 | 4.586 | 19.975 | 24.152 | 0 |
| bolt_to_tray | elbow | -20.315 | 16.011 | -0.509 | 0.330 | 9.472 | 14.375 | 0 |
| bolt_to_tray | wrist_1 | -45.355 | 41.556 | 1.430 | 0.082 | 23.859 | 31.525 | 0 |
| bolt_to_tray | wrist_2 | -28.703 | 27.097 | -0.061 | 0.027 | 7.637 | 19.700 | 0 |
| bolt_to_tray | wrist_3 | -68.326 | 72.065 | 0.875 | 0.024 | 32.955 | 43.869 | 43 |
| nut_to_fixture | shoulder_pan | -23.719 | 18.031 | -0.322 | 0.058 | 11.184 | 17.816 | 0 |
| nut_to_fixture | shoulder_lift | -28.989 | 30.070 | -1.203 | 4.783 | 22.763 | 27.342 | 0 |
| nut_to_fixture | elbow | -15.968 | 17.090 | 0.415 | 0.223 | 7.383 | 12.098 | 0 |
| nut_to_fixture | wrist_1 | -46.476 | 39.525 | 0.992 | 0.074 | 28.684 | 38.495 | 0 |
| nut_to_fixture | wrist_2 | -53.453 | 45.596 | -0.023 | 0.023 | 7.021 | 23.793 | 1 |
| nut_to_fixture | wrist_3 | -67.471 | 59.664 | -0.280 | 0.034 | 38.401 | 49.739 | 47 |
| bolt_to_fixture | shoulder_pan | -23.329 | 23.849 | -0.091 | 0.143 | 13.273 | 18.384 | 0 |
| bolt_to_fixture | shoulder_lift | -32.784 | 35.598 | -1.024 | 4.657 | 25.501 | 31.089 | 0 |
| bolt_to_fixture | elbow | -20.786 | 22.180 | 0.457 | 0.364 | 10.846 | 18.144 | 0 |
| bolt_to_fixture | wrist_1 | -81.178 | 58.283 | 0.473 | 0.142 | 39.239 | 53.360 | 96 |
| bolt_to_fixture | wrist_2 | -62.372 | 51.497 | 0.153 | 0.139 | 32.778 | 41.707 | 9 |
| bolt_to_fixture | wrist_3 | -68.992 | 74.074 | 0.672 | 0.052 | 42.938 | 53.908 | 118 |

## Gripper — all rows

| Task | Cmd 0 | Cmd 0.8 | Cmd other | State min | State p05 | State p50 | State p95 | State max | Mean abs(cmd−state) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 5476 | 11474 | 5460 | 0.0088 | 0.2026 | 0.7489 | 0.8018 | 1.0000 | 0.0924 |
| bolt_to_tray | 1931 | 6106 | 3511 | 0.0088 | 0.1982 | 0.7930 | 0.8018 | 0.8018 | 0.0609 |
| nut_to_fixture | 1444 | 2884 | 1288 | 0.1366 | 0.3084 | 0.7571 | 0.8018 | 0.8018 | 0.1118 |
| bolt_to_fixture | 2101 | 2484 | 661 | 0.2731 | 0.2775 | 0.5618 | 0.8018 | 1.0000 | 0.1410 |

## Terminal and threshold detail

- Terminal max |proxy|: 0.024622023 rad.
- Biggest proxy: 0.081177533 rad, episode 53, frame 147, task bolt_to_fixture.
- Max-axis |proxy| p50/p95/p99 (rad): [0.008441508, 0.040136912, 0.050684501].
- Counts at >0.055 / >0.075 / >0.10 rad: [131, 9, 0].
- Within 1e-6 rad of 0.05: 0 rows.
- Joint ordering verified against meta/info.json: shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3.
