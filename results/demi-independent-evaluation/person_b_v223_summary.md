# Reality Check v22.3 independent evaluation

## Recommendation

Use D. The held-out equal-task mean changed by +0.30 points for D across 128 matched pairs. Completions were 126 in A and 126 in D. Protective stops were 0 in A and 0 in D. The public 95% paired score interval includes zero (-0.07 to +0.60). The synthetic 95% paired score interval includes zero (-1.13 to +1.72). The aggregate 95% paired score interval includes zero (-0.78 to +1.35).

Selection record

```json
{
  "candidate": "D",
  "status": "validated",
  "reason": "Provisional comparison over 64 common task/seed pairs per candidate. Arm D ranked first among eligible candidates with a +1.32-point paired mean change across eight equally weighted tasks. Eligibility requires a gain and no added protective stops. Ties favor more completions, then arm C.",
  "screen": {
    "C": {
      "matched_pairs": 64,
      "mean_score_delta": -0.1892701801607719,
      "per_task_score_delta": {
        "bolt_and_nut_to_fixture": -0.23105354151084256,
        "bolt_to_tray": 0.0,
        "mock_bolt_on_washer": 0.0,
        "mock_bolt_standing_tray": -1.8523295190623497,
        "mock_m24_hole_decoy": 0.0,
        "mock_m36_then_m24": -0.10180259399418645,
        "mock_washer_on_standing_bolt": 0.6710242132812034,
        "mock_washer_over_hole": 0.0
      },
      "baseline_completions": 64,
      "candidate_completions": 64,
      "baseline_protective_stops": 0,
      "candidate_protective_stops": 0,
      "eligible": false
    },
    "D": {
      "matched_pairs": 64,
      "mean_score_delta": 1.3217125210776255,
      "per_task_score_delta": {
        "bolt_and_nut_to_fixture": 0.26414470120999844,
        "bolt_to_tray": 0.0,
        "mock_bolt_on_washer": 7.2260846637116725,
        "mock_bolt_standing_tray": 0.0,
        "mock_m24_hole_decoy": 3.083470803699333,
        "mock_m36_then_m24": 0.0,
        "mock_washer_on_standing_bolt": 0.0,
        "mock_washer_over_hole": 0.0
      },
      "baseline_completions": 64,
      "candidate_completions": 64,
      "baseline_protective_stops": 0,
      "candidate_protective_stops": 0,
      "eligible": true
    }
  },
  "confirmation_seeds": [
    9100,
    9101,
    9102,
    9103,
    9104,
    9105,
    9106,
    9107,
    9108,
    9109,
    9110,
    9111,
    9112,
    9113,
    9114,
    9115
  ],
  "matched_seeds_by_task": {
    "bolt_and_nut_to_fixture": [
      9000,
      9001,
      9002,
      9003,
      9004,
      9005,
      9006,
      9007
    ],
    "bolt_to_tray": [
      9000,
      9001,
      9002,
      9003,
      9004,
      9005,
      9006,
      9007
    ],
    "mock_bolt_on_washer": [
      9000,
      9001,
      9002,
      9003,
      9004,
      9005,
      9006,
      9007
    ],
    "mock_bolt_standing_tray": [
      9000,
      9001,
      9002,
      9003,
      9004,
      9005,
      9006,
      9007
    ],
    "mock_m24_hole_decoy": [
      9000,
      9001,
      9002,
      9003,
      9004,
      9005,
      9006,
      9007
    ],
    "mock_m36_then_m24": [
      9000,
      9001,
      9002,
      9003,
      9004,
      9005,
      9006,
      9007
    ],
    "mock_washer_on_standing_bolt": [
      9000,
      9001,
      9002,
      9003,
      9004,
      9005,
      9006,
      9007
    ],
    "mock_washer_over_hole": [
      9000,
      9001,
      9002,
      9003,
      9004,
      9005,
      9006,
      9007
    ]
  },
  "basis_before_confirmation": {
    "candidate": "D",
    "status": "provisional_selected",
    "reason": "Provisional comparison over 64 common task/seed pairs per candidate. Arm D ranked first among eligible candidates with a +1.32-point paired mean change across eight equally weighted tasks. Eligibility requires a gain and no added protective stops. Ties favor more completions, then arm C.",
    "screen": {
      "C": {
        "matched_pairs": 64,
        "mean_score_delta": -0.1892701801607719,
        "per_task_score_delta": {
          "bolt_and_nut_to_fixture": -0.23105354151084256,
          "bolt_to_tray": 0.0,
          "mock_bolt_on_washer": 0.0,
          "mock_bolt_standing_tray": -1.8523295190623497,
          "mock_m24_hole_decoy": 0.0,
          "mock_m36_then_m24": -0.10180259399418645,
          "mock_washer_on_standing_bolt": 0.6710242132812034,
          "mock_washer_over_hole": 0.0
        },
        "baseline_completions": 64,
        "candidate_completions": 64,
        "baseline_protective_stops": 0,
        "candidate_protective_stops": 0,
        "eligible": false
      },
      "D": {
        "matched_pairs": 64,
        "mean_score_delta": 1.3217125210776255,
        "per_task_score_delta": {
          "bolt_and_nut_to_fixture": 0.26414470120999844,
          "bolt_to_tray": 0.0,
          "mock_bolt_on_washer": 7.2260846637116725,
          "mock_bolt_standing_tray": 0.0,
          "mock_m24_hole_decoy": 3.083470803699333,
          "mock_m36_then_m24": 0.0,
          "mock_washer_on_standing_bolt": 0.0,
          "mock_washer_over_hole": 0.0
        },
        "baseline_completions": 64,
        "candidate_completions": 64,
        "baseline_protective_stops": 0,
        "candidate_protective_stops": 0,
        "eligible": true
      }
    },
    "confirmation_seeds": [
      9100,
      9101,
      9102,
      9103,
      9104,
      9105,
      9106,
      9107,
      9108,
      9109,
      9110,
      9111,
      9112,
      9113,
      9114,
      9115
    ],
    "matched_seeds_by_task": {
      "bolt_and_nut_to_fixture": [
        9000,
        9001,
        9002,
        9003,
        9004,
        9005,
        9006,
        9007
      ],
      "bolt_to_tray": [
        9000,
        9001,
        9002,
        9003,
        9004,
        9005,
        9006,
        9007
      ],
      "mock_bolt_on_washer": [
        9000,
        9001,
        9002,
        9003,
        9004,
        9005,
        9006,
        9007
      ],
      "mock_bolt_standing_tray": [
        9000,
        9001,
        9002,
        9003,
        9004,
        9005,
        9006,
        9007
      ],
      "mock_m24_hole_decoy": [
        9000,
        9001,
        9002,
        9003,
        9004,
        9005,
        9006,
        9007
      ],
      "mock_m36_then_m24": [
        9000,
        9001,
        9002,
        9003,
        9004,
        9005,
        9006,
        9007
      ],
      "mock_washer_on_standing_bolt": [
        9000,
        9001,
        9002,
        9003,
        9004,
        9005,
        9006,
        9007
      ],
      "mock_washer_over_hole": [
        9000,
        9001,
        9002,
        9003,
        9004,
        9005,
        9006,
        9007
      ]
    }
  },
  "recommended_arm": "D",
  "recommendation": "Use D. The held-out equal-task mean changed by +0.30 points for D across 128 matched pairs. Completions were 126 in A and 126 in D. Protective stops were 0 in A and 0 in D. The public 95% paired score interval includes zero (-0.07 to +0.60). The synthetic 95% paired score interval includes zero (-1.13 to +1.72). The aggregate 95% paired score interval includes zero (-0.78 to +1.35).",
  "confirmation_summary": {
    "public": {
      "pairs": 32,
      "seeds": 16,
      "paired_score_delta_ci95": [
        -0.06979863816588106,
        0.5983168367331944
      ],
      "gained_successes": 0,
      "lost_successes": 0,
      "arms": {
        "A": {
          "equal_task_score_mean": 90.69933625374591,
          "mean_scores_by_task": {
            "bolt_and_nut_to_fixture": 77.60231939188178,
            "bolt_to_tray": 103.79635311561003
          },
          "completions": 31,
          "protective_stops": 0,
          "peak_safety": {
            "tcp_force_n": 394.6339090398195,
            "momentum_kg_m_s": 5.710205205606653,
            "power_w": 71.21678610243734
          },
          "clamp_reports": 32,
          "episodes_with_clamps": 0
        },
        "D": {
          "equal_task_score_mean": 90.93943676421176,
          "mean_scores_by_task": {
            "bolt_and_nut_to_fixture": 78.08252041281351,
            "bolt_to_tray": 103.79635311561003
          },
          "completions": 31,
          "protective_stops": 0,
          "peak_safety": {
            "tcp_force_n": 394.6339090398195,
            "momentum_kg_m_s": 5.710205205606653,
            "power_w": 71.21678610243734
          },
          "clamp_reports": 32,
          "episodes_with_clamps": 0
        }
      },
      "equal_task_score_delta": 0.2401005104658509
    },
    "synthetic": {
      "pairs": 96,
      "seeds": 16,
      "paired_score_delta_ci95": [
        -1.1341863364238594,
        1.7212355717847991
      ],
      "gained_successes": 0,
      "lost_successes": 0,
      "arms": {
        "A": {
          "equal_task_score_mean": 92.08921213442315,
          "mean_scores_by_task": {
            "mock_bolt_on_washer": 81.32799536780337,
            "mock_bolt_standing_tray": 102.1017381614473,
            "mock_m24_hole_decoy": 88.63328992632219,
            "mock_m36_then_m24": 90.18251661279879,
            "mock_washer_on_standing_bolt": 94.62893588462104,
            "mock_washer_over_hole": 95.66079685354616
          },
          "completions": 95,
          "protective_stops": 0,
          "peak_safety": {
            "tcp_force_n": 95.43747425760242,
            "momentum_kg_m_s": 6.87713615361307,
            "power_w": 56.660164849808055
          },
          "clamp_reports": 96,
          "episodes_with_clamps": 0
        },
        "D": {
          "equal_task_score_mean": 92.41579591721955,
          "mean_scores_by_task": {
            "mock_bolt_on_washer": 78.86867888516277,
            "mock_bolt_standing_tray": 102.1017381614473,
            "mock_m24_hole_decoy": 93.05418721007382,
            "mock_m36_then_m24": 90.18251661279879,
            "mock_washer_on_standing_bolt": 94.62893588462104,
            "mock_washer_over_hole": 95.65871874921359
          },
          "completions": 95,
          "protective_stops": 0,
          "peak_safety": {
            "tcp_force_n": 95.43747425760242,
            "momentum_kg_m_s": 6.87713615361307,
            "power_w": 56.660164849808055
          },
          "clamp_reports": 96,
          "episodes_with_clamps": 0
        }
      },
      "equal_task_score_delta": 0.3265837827964049
    },
    "aggregate": {
      "pairs": 128,
      "seeds": 16,
      "paired_score_delta_ci95": [
        -0.7751386390292905,
        1.3518487574303184
      ],
      "gained_successes": 0,
      "lost_successes": 0,
      "arms": {
        "A": {
          "equal_task_score_mean": 91.74174316425383,
          "mean_scores_by_task": {
            "bolt_and_nut_to_fixture": 77.60231939188178,
            "bolt_to_tray": 103.79635311561003,
            "mock_bolt_on_washer": 81.32799536780337,
            "mock_bolt_standing_tray": 102.1017381614473,
            "mock_m24_hole_decoy": 88.63328992632219,
            "mock_m36_then_m24": 90.18251661279879,
            "mock_washer_on_standing_bolt": 94.62893588462104,
            "mock_washer_over_hole": 95.66079685354616
          },
          "completions": 126,
          "protective_stops": 0,
          "peak_safety": {
            "tcp_force_n": 394.6339090398195,
            "momentum_kg_m_s": 6.87713615361307,
            "power_w": 71.21678610243734
          },
          "clamp_reports": 128,
          "episodes_with_clamps": 0
        },
        "D": {
          "equal_task_score_mean": 92.0467061289676,
          "mean_scores_by_task": {
            "bolt_and_nut_to_fixture": 78.08252041281351,
            "bolt_to_tray": 103.79635311561003,
            "mock_bolt_on_washer": 78.86867888516277,
            "mock_bolt_standing_tray": 102.1017381614473,
            "mock_m24_hole_decoy": 93.05418721007382,
            "mock_m36_then_m24": 90.18251661279879,
            "mock_washer_on_standing_bolt": 94.62893588462104,
            "mock_washer_over_hole": 95.65871874921359
          },
          "completions": 126,
          "protective_stops": 0,
          "peak_safety": {
            "tcp_force_n": 394.6339090398195,
            "momentum_kg_m_s": 6.87713615361307,
            "power_w": 71.21678610243734
          },
          "clamp_reports": 128,
          "episodes_with_clamps": 0
        }
      },
      "equal_task_score_delta": 0.3049629647137664
    }
  },
  "full_screen_candidate": "D"
}
```

## Method

A uses v22.3 defaults, C adds `ZS_STAND_SLOW=1`, and D sets `ZS_PERC_HELD_SETTLE=6`. The shared evaluation settings retain `ZS_CONTACT_SLOW=1` and segmented M16 straightening.

Part and safety outcomes come from paired episodes with the same task and seed. Mean points use all scored pairs. The common-success columns use pairs completed by both arms. Quality is on the evaluator’s 0–1 scale. Group means weight each observed pair equally, so a balanced comparison gives each task equal weight. The 95% intervals are percentiles from 4,000 paired bootstrap draws, resampling whole seeds within each scope. Intervals from small samples are descriptive.

The initial bore pause adds `J45_SETTLE` when `J45_STEP > JOINT_STEP`. At the default fast wrist setting, A and C hold for 7 steps initially and 3 after straightening. D holds for 10 and 6 steps. Each executed M16 straightening segment also holds for `HELD_SETTLE`, which is 3 steps in A and C or 6 steps in D.

## Screening · seeds 9000–9007

Recorded 192 of 192 scored episodes (A 64, C 64, D 64).

### C versus A

| Scope | Pairs | Mean points A → candidate (Δ) | 95% score Δ CI | Completion (Δ pp) | Gained/lost | Common successes | Common-success points | Quality | Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Public | 16 | 93.39 → 93.27 (-0.12) | [-0.65, +0.35] | 16/16 → 16/16 (+0.0 pp) | 0/0 | 16 | 93.39 → 93.27 (-0.12) | 0.787 → 0.780 (-0.007) | 309.4 → 308.4 (-1.0) |
| `bolt_and_nut_to_fixture` | 8 | 80.67 → 80.44 (-0.23) | [-1.31, +0.71] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 80.67 → 80.44 (-0.23) | 0.574 → 0.560 (-0.013) | 478.9 → 476.9 (-2.0) |
| `bolt_to_tray` | 8 | 106.10 → 106.10 (+0.00) | [+0.00, +0.00] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 106.10 → 106.10 (+0.00) | 1.000 → 1.000 (+0.000) | 139.9 → 139.9 (+0.0) |
| Synthetic | 48 | 90.62 → 90.41 (-0.21) | [-0.37, -0.02] | 48/48 → 48/48 (+0.0 pp) | 0/0 | 48 | 90.62 → 90.41 (-0.21) | 0.683 → 0.686 (+0.003) | 236.4 → 240.7 (+4.3) |
| `mock_bolt_on_washer` | 8 | 75.96 → 75.96 (+0.00) | [+0.00, +0.00] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 75.96 → 75.96 (+0.00) | 0.263 → 0.263 (+0.000) | 352.0 → 352.0 (+0.0) |
| `mock_bolt_standing_tray` | 8 | 102.16 → 100.31 (-1.85) | [-2.18, -1.46] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 102.16 → 100.31 (-1.85) | 1.000 → 1.000 (+0.000) | 182.9 → 208.4 (+25.5) |
| `mock_m24_hole_decoy` | 8 | 87.53 → 87.53 (+0.00) | [+0.00, +0.00] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 87.53 → 87.53 (+0.00) | 0.616 → 0.616 (+0.000) | 231.1 → 231.1 (+0.0) |
| `mock_m36_then_m24` | 8 | 88.35 → 88.25 (-0.10) | [-0.25, +0.00] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 88.35 → 88.25 (-0.10) | 0.819 → 0.815 (-0.004) | 360.0 → 360.5 (+0.5) |
| `mock_washer_on_standing_bolt` | 8 | 88.78 → 89.46 (+0.67) | [-0.03, +1.64] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 88.78 → 89.46 (+0.67) | 0.548 → 0.566 (+0.019) | 155.0 → 155.0 (+0.0) |
| `mock_washer_over_hole` | 8 | 100.93 → 100.93 (+0.00) | [+0.00, +0.00] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 100.93 → 100.93 (+0.00) | 0.852 → 0.852 (+0.000) | 137.4 → 137.4 (+0.0) |

- **Public** 2 score gains, 2 regressions, 12 ties. Failure reasons in A were none. In C they were none.
  - `bolt_and_nut_to_fixture`, seed 9007, changed by -3.24 points.
  - `bolt_and_nut_to_fixture`, seed 9004, changed by -0.75 points.
- **Synthetic** 2 score gains, 12 regressions, 34 ties. Failure reasons in A were none. In C they were none.
  - `mock_bolt_standing_tray`, seed 9003, changed by -2.29 points.
  - `mock_bolt_standing_tray`, seed 9004, changed by -2.29 points.
  - `mock_bolt_standing_tray`, seed 9007, changed by -2.29 points.

### D versus A

| Scope | Pairs | Mean points A → candidate (Δ) | 95% score Δ CI | Completion (Δ pp) | Gained/lost | Common successes | Common-success points | Quality | Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Public | 16 | 93.39 → 93.52 (+0.13) | [-0.54, +0.80] | 16/16 → 16/16 (+0.0 pp) | 0/0 | 16 | 93.39 → 93.52 (+0.13) | 0.787 → 0.801 (+0.015) | 309.4 → 314.4 (+5.0) |
| `bolt_and_nut_to_fixture` | 8 | 80.67 → 80.94 (+0.26) | [-1.09, +1.60] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 80.67 → 80.94 (+0.26) | 0.574 → 0.603 (+0.029) | 478.9 → 488.9 (+10.0) |
| `bolt_to_tray` | 8 | 106.10 → 106.10 (+0.00) | [+0.00, +0.00] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 106.10 → 106.10 (+0.00) | 1.000 → 1.000 (+0.000) | 139.9 → 139.9 (+0.0) |
| Synthetic | 48 | 90.62 → 92.34 (+1.72) | [+0.24, +3.01] | 48/48 → 48/48 (+0.0 pp) | 0/0 | 48 | 90.62 → 92.34 (+1.72) | 0.683 → 0.752 (+0.069) | 236.4 → 239.2 (+2.8) |
| `mock_bolt_on_washer` | 8 | 75.96 → 83.18 (+7.23) | [+2.91, +11.02] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 75.96 → 83.18 (+7.23) | 0.263 → 0.593 (+0.330) | 352.0 → 360.0 (+8.0) |
| `mock_bolt_standing_tray` | 8 | 102.16 → 102.16 (+0.00) | [+0.00, +0.00] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 102.16 → 102.16 (+0.00) | 1.000 → 1.000 (+0.000) | 182.9 → 182.9 (+0.0) |
| `mock_m24_hole_decoy` | 8 | 87.53 → 90.61 (+3.08) | [-3.16, +8.71] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 87.53 → 90.61 (+3.08) | 0.616 → 0.700 (+0.083) | 231.1 → 239.9 (+8.8) |
| `mock_m36_then_m24` | 8 | 88.35 → 88.35 (+0.00) | [+0.00, +0.00] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 88.35 → 88.35 (+0.00) | 0.819 → 0.819 (+0.000) | 360.0 → 360.0 (+0.0) |
| `mock_washer_on_standing_bolt` | 8 | 88.78 → 88.78 (+0.00) | [+0.00, +0.00] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 88.78 → 88.78 (+0.00) | 0.548 → 0.548 (+0.000) | 155.0 → 155.0 (+0.0) |
| `mock_washer_over_hole` | 8 | 100.93 → 100.93 (+0.00) | [+0.00, +0.00] | 8/8 → 8/8 (+0.0 pp) | 0/0 | 8 | 100.93 → 100.93 (+0.00) | 0.852 → 0.852 (+0.000) | 137.4 → 137.4 (+0.0) |

- **Public** 3 score gains, 5 regressions, 8 ties. Failure reasons in A were none. In D they were none.
  - `bolt_and_nut_to_fixture`, seed 9007, changed by -3.36 points.
  - `bolt_and_nut_to_fixture`, seed 9000, changed by -0.43 points.
  - `bolt_and_nut_to_fixture`, seed 9005, changed by -0.17 points.
- **Synthetic** 12 score gains, 4 regressions, 32 ties. Failure reasons in A were none. In D they were none.
  - `mock_m24_hole_decoy`, seed 9005, changed by -11.54 points.
  - `mock_m24_hole_decoy`, seed 9007, changed by -9.23 points.
  - `mock_bolt_on_washer`, seed 9002, changed by -2.50 points.

### Safety observations

| Arm | Scored | Protective stops | Episodes with clamps | Peak TCP force (N) | Peak momentum (kg m/s) | Peak power (W) |
|---|---:|---:|---:|---:|---:|---:|
| A | 64 | 0 | 0/64 | 1693.58 | 6.69 | 64.29 |
| C | 64 | 0 | 0/64 | 1693.58 | 5.68 | 64.29 |
| D | 64 | 0 | 0/64 | 2034.05 | 6.69 | 63.29 |

## Reserved-seed confirmation

Recorded 256 of 256 scored episodes (A 128, C 0, D 128).

### D versus A

| Scope | Pairs | Mean points A → candidate (Δ) | 95% score Δ CI | Completion (Δ pp) | Gained/lost | Common successes | Common-success points | Quality | Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Aggregate | 128 | 91.74 → 92.05 (+0.30) | [-0.78, +1.35] | 126/128 → 126/128 (+0.0 pp) | 0/0 | 126 | 93.09 → 93.40 (+0.31) | 0.780 → 0.791 (+0.011) | 256.6 → 259.6 (+2.9) |
| Public | 32 | 90.70 → 90.94 (+0.24) | [-0.07, +0.60] | 31/32 → 31/32 (+0.0 pp) | 0/0 | 31 | 93.34 → 93.59 (+0.25) | 0.838 → 0.854 (+0.017) | 336.4 → 340.0 (+3.6) |
| `bolt_and_nut_to_fixture` | 16 | 77.60 → 78.08 (+0.48) | [-0.14, +1.20] | 15/16 → 15/16 (+0.0 pp) | 0/0 | 15 | 82.19 → 82.70 (+0.51) | 0.665 → 0.699 (+0.034) | 508.2 → 515.6 (+7.4) |
| `bolt_to_tray` | 16 | 103.80 → 103.80 (+0.00) | [+0.00, +0.00] | 16/16 → 16/16 (+0.0 pp) | 0/0 | 16 | 103.80 → 103.80 (+0.00) | 1.000 → 1.000 (+0.000) | 175.4 → 175.4 (+0.0) |
| Synthetic | 96 | 92.09 → 92.42 (+0.33) | [-1.13, +1.72] | 95/96 → 95/96 (+0.0 pp) | 0/0 | 95 | 93.01 → 93.34 (+0.33) | 0.761 → 0.770 (+0.010) | 230.6 → 233.3 (+2.7) |
| `mock_bolt_on_washer` | 16 | 81.33 → 78.87 (-2.46) | [-7.46, +2.46] | 16/16 → 16/16 (+0.0 pp) | 0/0 | 16 | 81.33 → 78.87 (-2.46) | 0.496 → 0.396 (-0.100) | 349.8 → 358.0 (+8.2) |
| `mock_bolt_standing_tray` | 16 | 102.10 → 102.10 (+0.00) | [+0.00, +0.00] | 16/16 → 16/16 (+0.0 pp) | 0/0 | 16 | 102.10 → 102.10 (+0.00) | 0.994 → 0.994 (+0.000) | 181.3 → 181.3 (+0.0) |
| `mock_m24_hole_decoy` | 16 | 88.63 → 93.05 (+4.42) | [-1.23, +10.23] | 16/16 → 16/16 (+0.0 pp) | 0/0 | 16 | 88.63 → 93.05 (+4.42) | 0.612 → 0.769 (+0.157) | 205.0 → 213.1 (+8.1) |
| `mock_m36_then_m24` | 16 | 90.18 → 90.18 (+0.00) | [+0.00, +0.00] | 16/16 → 16/16 (+0.0 pp) | 0/0 | 16 | 90.18 → 90.18 (+0.00) | 0.875 → 0.875 (+0.000) | 349.0 → 349.0 (+0.0) |
| `mock_washer_on_standing_bolt` | 16 | 94.63 → 94.63 (+0.00) | [+0.00, +0.00] | 16/16 → 16/16 (+0.0 pp) | 0/0 | 16 | 94.63 → 94.63 (+0.00) | 0.720 → 0.720 (+0.000) | 155.3 → 155.3 (+0.0) |
| `mock_washer_over_hole` | 16 | 95.66 → 95.66 (-0.00) | [-0.01, +0.00] | 15/16 → 15/16 (+0.0 pp) | 0/0 | 15 | 101.76 → 101.75 (-0.00) | 0.874 → 0.874 (-0.000) | 137.1 → 137.1 (+0.0) |

- **Public** 5 score gains, 9 regressions, 18 ties. Failure reasons in A were step_limit ×1. In D they were step_limit ×1.
  - `bolt_and_nut_to_fixture`, seed 9107, changed by -1.71 points.
  - `bolt_and_nut_to_fixture`, seed 9104, changed by -0.29 points.
  - `bolt_and_nut_to_fixture`, seed 9103, changed by -0.23 points.
- **Synthetic** 15 score gains, 18 regressions, 63 ties. Failure reasons in A were step_limit ×1. In D they were step_limit ×1.
  - `mock_bolt_on_washer`, seed 9101, changed by -21.98 points.
  - `mock_m24_hole_decoy`, seed 9100, changed by -16.75 points.
  - `mock_bolt_on_washer`, seed 9114, changed by -15.12 points.

### Safety observations

| Arm | Scored | Protective stops | Episodes with clamps | Peak TCP force (N) | Peak momentum (kg m/s) | Peak power (W) |
|---|---:|---:|---:|---:|---:|---:|
| A | 128 | 0 | 0/128 | 394.63 | 6.88 | 71.22 |
| C | 0 | — | — | — | — | — |
| D | 128 | 0 | 0/128 | 394.63 | 6.88 | 71.22 |

## Observed Modal runtime

| Phase | Worker groups | Worker seconds reported |
|---|---:|---:|
| confirmation | 64 | 3179.7 |
| screen | 48 | 2489.1 |

```json
{
  "engine_and_packages": [
    {
      "engine": {
        "mujoco_gl": "egl",
        "jpeg_quality": 90,
        "render_offsamples": "0",
        "safety_stop": "measure",
        "mujoco": "4.0.1",
        "pillow": "13.0.0"
      },
      "python": "3.12.3",
      "packages": {
        "torch": "2.14.1",
        "torchvision": "0.29.1",
        "mujoco": "4.0.1",
        "numpy": "2.2.6",
        "scipy": "1.18.1",
        "pillow": "13.0.0",
        "safetensors": "0.8.0"
      },
      "renderer": {
        "vendor": "NVIDIA Corporation",
        "renderer": "NVIDIA H100 80GB HBM3/PCIe/SSE2",
        "version": "4.6.0 NVIDIA 620.70.06"
      }
    }
  ],
  "effective_arm_configuration": [
    {
      "arm": "A",
      "source": "/opt/demi-v223/submission/policy/assembly.py",
      "assembly_py_sha256": "bb814aadd760d80e7fd645200d35c7230632c24e13df415b98429761c14acd8a",
      "stand_slow": false,
      "contact_slow": true,
      "segmented_m16_straightening": true,
      "held_settle_steps": 3,
      "j45_settle_steps": 4,
      "normal_initial_bore_pause_steps": 7,
      "post_straightening_pause_steps": 3,
      "gpu_name": "NVIDIA H100 80GB HBM3",
      "cuda_capability": [
        9,
        0
      ],
      "bf16_supported": true,
      "matmul_allow_tf32": false,
      "cudnn_allow_tf32": true
    },
    {
      "arm": "D",
      "source": "/opt/demi-v223/submission/policy/assembly.py",
      "assembly_py_sha256": "bb814aadd760d80e7fd645200d35c7230632c24e13df415b98429761c14acd8a",
      "stand_slow": false,
      "contact_slow": true,
      "segmented_m16_straightening": true,
      "held_settle_steps": 6,
      "j45_settle_steps": 4,
      "normal_initial_bore_pause_steps": 10,
      "post_straightening_pause_steps": 6,
      "gpu_name": "NVIDIA H100 80GB HBM3",
      "cuda_capability": [
        9,
        0
      ],
      "bf16_supported": true,
      "matmul_allow_tf32": false,
      "cudnn_allow_tf32": true
    },
    {
      "arm": "C",
      "source": "/opt/demi-v223/submission/policy/assembly.py",
      "assembly_py_sha256": "bb814aadd760d80e7fd645200d35c7230632c24e13df415b98429761c14acd8a",
      "stand_slow": true,
      "contact_slow": true,
      "segmented_m16_straightening": true,
      "held_settle_steps": 3,
      "j45_settle_steps": 4,
      "normal_initial_bore_pause_steps": 7,
      "post_straightening_pause_steps": 3,
      "gpu_name": "NVIDIA H100 80GB HBM3",
      "cuda_capability": [
        9,
        0
      ],
      "bf16_supported": true,
      "matmul_allow_tf32": false,
      "cudnn_allow_tf32": true
    }
  ],
  "observed_model_devices": [
    {
      "arm": "A",
      "scene_pose": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": null
      },
      "inventory": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      },
      "held_bolt": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      },
      "held_v2": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": null
      }
    },
    {
      "arm": "D",
      "scene_pose": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": null
      },
      "inventory": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      },
      "held_bolt": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      },
      "held_v2": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": null
      }
    },
    {
      "arm": "C",
      "scene_pose": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": null
      },
      "inventory": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      },
      "held_bolt": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      },
      "held_v2": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": null
      }
    },
    {
      "arm": "A",
      "scene_pose": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": null
      },
      "inventory": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      },
      "held_bolt": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      },
      "held_v2": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      }
    },
    {
      "arm": "C",
      "scene_pose": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": null
      },
      "inventory": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      },
      "held_bolt": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      },
      "held_v2": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      }
    },
    {
      "arm": "D",
      "scene_pose": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": null
      },
      "inventory": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      },
      "held_bolt": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      },
      "held_v2": {
        "device": "cuda:0",
        "parameter_dtype": "torch.float32",
        "fp32_fallback": false
      }
    }
  ]
}
```

## Provenance and settings

```json
{
  "policy_commit": "ab7b0306e385c6bed990dbf2ae44159b96706557",
  "harness_commit": "c6012d0756bb3b9195fb6d65c7e333869eae689b",
  "model_repository": "Dyst0/zero-shot-rc-perception",
  "model_revision": "4c3ec10da45221edd914dddee27243423cf53e50",
  "image": "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4",
  "image_tag": "v13",
  "contestant_bundle_sha256": "fea65b4d6e53270716540c18d2a466ff359385323f49324324167485d2f8393d",
  "engine_tree_sha256": "a499cc5ae240a9d266313e2decdf4dfb0cb4866519978699a09c9c31200715a8",
  "original_policy_entry_point": "policy.assembly:Policy",
  "evaluation_entry_point": "v223_cuda_override:Policy",
  "assembly_py_sha256": "bb814aadd760d80e7fd645200d35c7230632c24e13df415b98429761c14acd8a",
  "cuda_override_sha256": "78e9a5c3459b5f2b8bebc951aaaaa8e4e1aa3d81ce40a2b2f1e15b20d1ca21b5",
  "harness_eval_sha256": "902cacfdbfb16d8aa908bf36b1b4a93678a3aaa9bfb36f97395b5023dafcfa37",
  "original_synthetic_suite_sha256": "f7ced17e82efdef62feae3423f3dbf3e311d507be69c8e82a5162408a8e24d7c",
  "selected_synthetic_suite_sha256": "74ec5834fea54b1600057eaf59a7a7947b8d8e2f691d054cd8383069df01525a",
  "task_groups": {
    "public": [
      "bolt_to_tray",
      "bolt_and_nut_to_fixture"
    ],
    "synthetic": [
      "mock_m24_hole_decoy",
      "mock_m36_then_m24",
      "mock_washer_over_hole",
      "mock_washer_on_standing_bolt",
      "mock_bolt_on_washer",
      "mock_bolt_standing_tray"
    ]
  },
  "task_definitions": {
    "public": [
      {
        "task_id": "bolt_to_tray",
        "kind": "tabletop",
        "visibility": "public",
        "wire_id": "1",
        "clutter": [
          {
            "part": "nut_m12"
          },
          {
            "part": "nut_m16"
          },
          {
            "part": "nut_m20"
          },
          {
            "part": "nut_m24"
          }
        ],
        "description": "P1 (seen). Even seeds: an ISO 4017 M30x100 bolt (printed grey PLA, about 65 g) off the fixture's -y side, lying on its side (half of them), leaning on its head against the fixture's -y face (a quarter) or standing on its head (a quarter). Odd seeds: a DIN 125-A M33 washer (60 mm OD, about 7 g) lying flat. Leave the part in the fixture tray, released and at rest (a bolt with its head and tip inside the tray, in any pose).",
        "variants": [
          {
            "instructions": [
              "Pick up the bolt and place it in the tray.",
              "Put the bolt in the tray.",
              "Drop the bolt into the tray.",
              "Move the bolt to the tray.",
              "Place the bolt in the tray.",
              "Pick up the bolt and put it in the tray.",
              "Set the bolt down in the tray.",
              "Carry the bolt over to the tray."
            ],
            "parts": [
              {
                "id": "bolt",
                "part": "bolt_m30x100",
                "spawn": {
                  "xy": [
                    0.72,
                    -0.22
                  ],
                  "jitter": [
                    0.06,
                    0.06
                  ],
                  "yaw_deg": 0,
                  "yaw_jitter_deg": 180,
                  "pose": {
                    "lying": 2,
                    "leaning": 1,
                    "standing": 1
                  }
                }
              }
            ],
            "goals": [
              {
                "part": "bolt",
                "seat": "tray"
              }
            ]
          },
          {
            "instructions": [
              "Pick up the washer and place it in the tray.",
              "Put the washer in the tray.",
              "Move the washer to the tray.",
              "Place the washer in the tray.",
              "Pick up the washer and put it in the tray.",
              "Drop the washer into the tray.",
              "Set the washer down in the tray.",
              "Carry the washer over to the tray."
            ],
            "parts": [
              {
                "id": "washer",
                "part": "washer_m33",
                "spawn": {
                  "xy": [
                    0.72,
                    -0.22
                  ],
                  "jitter": [
                    0.06,
                    0.06
                  ],
                  "yaw_deg": 0,
                  "yaw_jitter_deg": 30
                }
              }
            ],
            "goals": [
              {
                "part": "washer",
                "seat": "tray"
              }
            ]
          }
        ],
        "ordered": false,
        "notes": "Variants: seed % 2 (even: the bolt, odd: the washer), each with its own phrasings and goal picture. Every part is grey PLA, so no phrasing names a material or colour. The bolt's start pose is drawn per seed (spawn pose weights 2:1:1); the leaning one stands 3-8 degrees past its tip-over angle against the block face. Spawn: a 12x12 cm square off the fixture's -y side, the bolt's head in any direction. A blind replay of one seed's actions misses the part on most others. Expert: train/experts/bolt_to_tray.py."
      },
      {
        "task_id": "bolt_and_nut_to_fixture",
        "kind": "tabletop",
        "visibility": "public",
        "wire_id": "2",
        "instructions": [
          "Insert the smaller bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
          "Put the smaller bolt in the hole that matches its size and the nut in the hex pocket that matches its size.",
          "Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.",
          "Insert the smaller bolt into its hole and seat the nut in its hex pocket.",
          "Place the nut in the hex pocket that matches its size and the smaller bolt in the hole that matches its size.",
          "Put the smaller of the two bolts in its matching hole, then the nut in its matching hex pocket.",
          {
            "text": "Insert the bolt nearer the tray into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
            "when": [
              "nearest:small_bolt:tray"
            ]
          },
          "Insert the shorter bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
          "Seat the nut in its hex pocket and the smaller bolt in its hole."
        ],
        "clutter": [
          {
            "part": "washer_m12"
          },
          {
            "part": "washer_m16"
          },
          {
            "part": "washer_m20"
          }
        ],
        "description": "P2 (seen). An ISO 4017 M16x50 and an M24x70 bolt and an ISO 4032 M30 nut on the table, all printed grey PLA (9 g, 30 g and 21 g): the M16 lies on its side or (3 seeds in 10) leans on its head against the fixture's -y face; the nut lies flat or (3 in 10) stands on one of its side flats. Insert the M16 into the 20 mm hole and seat the M30 nut in the 51 mm hex pocket (the 60 mm pocket takes it loosely and does not count). Either order counts. The M24 bolt is a decoy: in any hole it zeroes the episode.",
        "parts": [
          {
            "id": "small_bolt",
            "part": "bolt_m16x50",
            "spawn": {
              "xy": [
                0.7,
                -0.15
              ],
              "jitter": [
                0.045,
                0.028
              ],
              "yaw_deg": 0,
              "yaw_jitter_deg": 30,
              "pose": {
                "lying": 7,
                "leaning": 3
              }
            }
          },
          {
            "id": "large_bolt",
            "part": "bolt_m24x70",
            "spawn": {
              "xy": [
                0.7,
                -0.34
              ],
              "jitter": [
                0.045,
                0.028
              ],
              "yaw_deg": 0,
              "yaw_jitter_deg": 30
            }
          },
          {
            "id": "nut",
            "part": "nut_m30",
            "spawn": {
              "xy": [
                0.87,
                -0.07
              ],
              "jitter": [
                0.03,
                0.04
              ],
              "yaw_deg": 0,
              "yaw_jitter_deg": 30,
              "pose": {
                "lying": 7,
                "on_edge": 3
              }
            }
          }
        ],
        "goals": [
          {
            "part": "small_bolt",
            "seat": "bore_m16"
          },
          {
            "part": "nut",
            "seat": "hex_m30"
          }
        ],
        "decoys": [
          {
            "part": "large_bolt",
            "not_in": [
              "bore_m16",
              "bore_m24",
              "bore_m30"
            ]
          }
        ],
        "ordered": false,
        "spawn_swap": true,
        "notes": "Order is not enforced (team decision): the instruction reads 'then' as the natural sequence, but each goal counts on its own (one of the two earns partial credit under the scoring rules), and both in either order is success. The decoy rule covers every hole: the M24 cannot enter the 20 mm hole, so 'not in bore_m16' alone never fires; standing the wrong bolt in its own 28 mm hole (or the 35 mm one) is the mistake the decoy tests. Hex pockets are not decoy seats: a lying bolt can rest across one by accident. Every part is the same grey PLA: the bolts differ only in size, which every phrasing names. Clutter is washers only (a nut would make 'the nut' ambiguous). Spawn: all three lie on the -y side in view of both side cameras, regions 9x6 cm, never closer than ~1 cm edge to edge; the two bolts side by side along y, the nut past the fixture's far -y corner (clear of the parked gripper in the left view). spawn_swap: on odd seeds the two bolts trade regions, so 'the middle bolt' is not 'the smaller', and a blind replay of one seed's actions fails on most others."
      }
    ],
    "synthetic": [
      {
        "task_id": "mock_m24_hole_decoy",
        "kind": "tabletop",
        "visibility": "public",
        "instructions": [
          "Insert the M24 bolt into its matching hole. Leave the shorter bolt out of the holes."
        ],
        "parts": [
          {
            "id": "target",
            "part": "bolt_m24x70",
            "spawn": {
              "xy": [
                0.7,
                -0.15
              ],
              "jitter": [
                0.025,
                0.02
              ]
            }
          },
          {
            "id": "decoy",
            "part": "bolt_m16x50",
            "spawn": {
              "xy": [
                0.7,
                -0.34
              ],
              "jitter": [
                0.025,
                0.02
              ]
            }
          }
        ],
        "spawn_swap": true,
        "goals": [
          {
            "part": "target",
            "seat": "bore_m24"
          }
        ],
        "decoys": [
          {
            "part": "decoy",
            "not_in": [
              "bore_m16",
              "bore_m24",
              "bore_m30"
            ]
          }
        ]
      },
      {
        "task_id": "mock_m36_then_m24",
        "kind": "tabletop",
        "visibility": "public",
        "instructions": [
          "Seat the larger nut in its matching pocket before seating the smaller nut in its own pocket."
        ],
        "parts": [
          {
            "id": "large",
            "part": "nut_m36",
            "spawn": {
              "xy": [
                0.7,
                -0.15
              ],
              "jitter": [
                0.025,
                0.02
              ]
            }
          },
          {
            "id": "small",
            "part": "nut_m24",
            "spawn": {
              "xy": [
                0.7,
                -0.34
              ],
              "jitter": [
                0.025,
                0.02
              ],
              "pose": {
                "lying": 3,
                "on_edge": 1
              }
            }
          }
        ],
        "spawn_swap": true,
        "ordered": true,
        "goals": [
          {
            "part": "large",
            "seat": "hex_m36"
          },
          {
            "part": "small",
            "seat": "hex_m24"
          }
        ]
      },
      {
        "task_id": "mock_washer_over_hole",
        "kind": "tabletop",
        "visibility": "public",
        "instructions": [
          "Lay the M33 washer flat and centered over the smallest hole."
        ],
        "parts": [
          {
            "id": "washer",
            "part": "washer_m33",
            "spawn": {
              "xy": [
                0.72,
                -0.22
              ],
              "jitter": [
                0.04,
                0.04
              ]
            }
          }
        ],
        "clutter": [
          {
            "part": "washer_m12"
          },
          {
            "part": "washer_m20"
          }
        ],
        "goals": [
          {
            "part": "washer",
            "seat": "bore_m16"
          }
        ]
      },
      {
        "task_id": "mock_washer_on_standing_bolt",
        "kind": "tabletop",
        "visibility": "public",
        "instructions": [
          "Slide the M33 washer down the standing M30 bolt until it rests on the bolt head."
        ],
        "parts": [
          {
            "id": "bolt",
            "part": "bolt_m30x100",
            "spawn": {
              "xy": [
                0.7,
                -0.15
              ],
              "jitter": [
                0.025,
                0.02
              ],
              "pose": "standing"
            }
          },
          {
            "id": "washer",
            "part": "washer_m33",
            "spawn": {
              "xy": [
                0.7,
                -0.34
              ],
              "jitter": [
                0.025,
                0.02
              ]
            }
          }
        ],
        "spawn_swap": true,
        "goals": [
          {
            "part": "washer",
            "on": "bolt"
          }
        ]
      },
      {
        "task_id": "mock_bolt_on_washer",
        "kind": "tabletop",
        "visibility": "public",
        "instructions": [
          "Center the washer over the largest hole first, then insert the M30 bolt through it into that hole."
        ],
        "parts": [
          {
            "id": "bolt",
            "part": "bolt_m30x100",
            "spawn": {
              "xy": [
                0.7,
                -0.15
              ],
              "jitter": [
                0.025,
                0.02
              ]
            }
          },
          {
            "id": "washer",
            "part": "washer_m33",
            "spawn": {
              "xy": [
                0.7,
                -0.34
              ],
              "jitter": [
                0.025,
                0.02
              ]
            }
          }
        ],
        "ordered": true,
        "goals": [
          {
            "part": "washer",
            "seat": "bore_m30"
          },
          {
            "part": "bolt",
            "seat": "bore_m30",
            "on": "washer"
          }
        ]
      },
      {
        "task_id": "mock_bolt_standing_tray",
        "kind": "tabletop",
        "visibility": "public",
        "instructions": [
          "Stand the M16 bolt on its head in the tray, with its shank pointing up."
        ],
        "parts": [
          {
            "id": "bolt",
            "part": "bolt_m16x50",
            "spawn": {
              "xy": [
                0.72,
                -0.22
              ],
              "jitter": [
                0.04,
                0.04
              ],
              "pose": {
                "lying": 3,
                "standing": 1
              }
            }
          }
        ],
        "clutter": [
          {
            "part": "nut_m16"
          },
          {
            "part": "washer_m16"
          }
        ],
        "goals": [
          {
            "part": "bolt",
            "seat": "tray",
            "pose": "standing"
          }
        ]
      }
    ]
  },
  "synthetic_selection": "The pinned suite has 12 definitions. The harness README identifies the six mock_* tasks as the canonical held-out suite.",
  "workspace": "oparaugunna",
  "gpu_request": "H100",
  "expected_gpu_name": "NVIDIA H100 80GB HBM3",
  "gpu_fallback_reason": "Prior oparaugunna L4 jobs waited for capacity; H100 supplied all comparison arms.",
  "precision": "Scene pose model CUDA float32; inventory and held towers CUDA BF16 autocast with float32 parameters.",
  "common_policy_environment": {
    "ZS_CONTACT_SLOW": "1",
    "ZS_SEGMENT_STRAIGHTEN": "1"
  },
  "arms": {
    "A": {
      "ZS_CONTACT_SLOW": "1",
      "ZS_SEGMENT_STRAIGHTEN": "1"
    },
    "C": {
      "ZS_CONTACT_SLOW": "1",
      "ZS_SEGMENT_STRAIGHTEN": "1",
      "ZS_STAND_SLOW": "1"
    },
    "D": {
      "ZS_CONTACT_SLOW": "1",
      "ZS_SEGMENT_STRAIGHTEN": "1",
      "ZS_PERC_HELD_SETTLE": "6"
    }
  },
  "settling_at_20_hz": {
    "A": {
      "held_steps": 3,
      "j45_extra_steps": 4,
      "initial_steps": 7,
      "post_straightening_steps": 3
    },
    "C": {
      "held_steps": 3,
      "j45_extra_steps": 4,
      "initial_steps": 7,
      "post_straightening_steps": 3
    },
    "D": {
      "held_steps": 6,
      "j45_extra_steps": 4,
      "initial_steps": 10,
      "post_straightening_steps": 6
    },
    "note": "The extra four apply only at the fast J4/J5 cap. The standing slow wrapper sets that cap to zero when active."
  },
  "engine_settings": {
    "variation": "public",
    "safety_stop": "measure",
    "max_steps": 1200,
    "act_budget_s": 90,
    "step_s": 0.05,
    "renderer": "egl"
  },
  "planned_seeds": {
    "screen": [
      9000,
      9001,
      9002,
      9003,
      9004,
      9005,
      9006,
      9007
    ],
    "confirmation": [
      9100,
      9101,
      9102,
      9103,
      9104,
      9105,
      9106,
      9107,
      9108,
      9109,
      9110,
      9111,
      9112,
      9113,
      9114,
      9115
    ]
  },
  "modal_client": "1.6.4"
}
```
