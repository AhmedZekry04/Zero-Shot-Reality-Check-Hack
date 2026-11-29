# Team Zero-Shot v17.1 evaluation

The v17.1 work is preserved on the local branch `demi-codex-improvements`. The v22.3 evaluation uses its own policy checkout, protocol, and results.

| Policy | Commit | Change |
| --- | --- | --- |
| v17.1 baseline | `c228b47aa94b69be1c45f15733cd82c5831b1e62` | Starting submission revision |
| Broad release | `62046b7e1b851206555ce7c7e3e35ab6dedde6f3` | Moves direct-bore bolt releases closer to the bore entrance |
| Validated candidate | `c5849dfdea39d507bbdedbc7b5578e864dc2225e` | Applies the release change to head-gripped direct-bore bolts and checks measured jaw opening before retreating |

## Validated candidate

| Team HTTP practice benchmark | Seeds | v17.1 mean | Candidate mean | Paired delta | Completions |
| --- | --- | ---: | ---: | ---: | --- |
| Synthetic M30 direct insertion | 9170–9175 | 64.34 | 68.28 | +3.94 | 5/6 → 5/6 |
| Public bolt and nut fixture control | 9003 | 83.31 | 83.31 | 0.00 | 1/1 → 1/1 |

Across the five common M30 successes, mean placement quality rose from 0.288 to 0.515 and mean steps rose from 393.8 to 397.4. Scores rose on four seeds and fell by 6.57 points on seed 9173. Both arms reached the 1,200-step limit on seed 9174. The public control reproduced the baseline's score and 595 steps. Six synthetic seeds and one public control limit the scope of the conclusion.

Both M30 arms recorded zero protective stops and zero clamps. Their peak simulated TCP force was 92.9 N, peak momentum was 3.63 kg·m/s, and peak power was 16.9 W. The candidate's public control recorded zero protective stops and zero clamps, with 109.1 N peak TCP force. [M30 results](C:/Users/opara/AppData/Local/Temp/zero-shot-demi-v171-20261129/team-http-h100-m30-9170.jsonl) · [Public control](C:/Users/opara/AppData/Local/Temp/zero-shot-demi-v171-20261129/team-http-h100-final-9003.jsonl)

## Broad release screens

| Paired practice benchmark | GPU | Seeds | v17.1 mean | Broad mean | Delta | Completions |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Synthetic direct insertion screen | H100 | 9130–9133 | 83.62 | 87.94 | +4.32 | 4/4 → 4/4 |
| Synthetic direct insertion validation | H100 | 9160–9168 | 74.05 | 75.82 | +1.77 | 8/9 → 8/9 |
| Public fixture development screen | L40S | 9130–9133 | 80.97 | 80.08 | −0.89 | 4/4 → 4/4 |
| Public fixture development validation | H100 | 9160–9168 | 64.14 | 65.24 | +1.10 | 7/9 → 7/9 |
| Public fixture, team HTTP evaluator | H100 | 9000–9003 | 81.52 | 79.33 | −2.18 | 4/4 → 4/4 |

The four-seed team fixture regression drove the head-grip restriction. That run's summary encountered an empty-suite reporting error after scoring, so the figures use the eight episode scores recovered from per-container logs. [Screen](C:/Users/opara/AppData/Local/Temp/zero-shot-demi-v171-20261129/paired-bore-h100-valid-9130.jsonl) · [L40S screen](C:/Users/opara/AppData/Local/Temp/zero-shot-demi-v171-20261129/paired-bore-l40s-9130.jsonl) · [Development validation](C:/Users/opara/AppData/Local/Temp/zero-shot-demi-v171-20261129/validate-bore-h100-9160.jsonl) · [Team HTTP episode logs](C:/Users/opara/AppData/Local/Temp/zero-shot-demi-v171-20261129/team-http-public-9000-episode-log.txt)

## Provenance and compute

- Final validation used the H100 Team HTTP evaluator from harness commit `c6012d0756bb3b9195fb6d65c7e333869eae689b`, the public engine profile, EGL rendering, 1,200 steps, and a 90-second cumulative act budget. The engine reported MuJoCo 4.0.1, Pillow 13.0.0, JPEG quality 90, zero offscreen multisamples, and safety-stop measurement mode. [Harness](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/tree/c6012d0756bb3b9195fb6d65c7e333869eae689b)
- The contestant policy image was `ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4`. Weights were `Dyst0/zero-shot-rc-perception` at `4c3ec10da45221edd914dddee27243423cf53e50`. [Model](https://huggingface.co/Dyst0/zero-shot-rc-perception/tree/4c3ec10da45221edd914dddee27243423cf53e50)
- All remote evaluation ran in the personal Modal workspace `oparaugunna` without shared volume mounts. The L4 capacity-queued job was cancelled. The OSMesa CPU renderer crashed, and final validation completed on H100. Observed GPU time across the v17.1 investigation was 1,937 seconds, or 32.3 minutes, for an estimated $1.93 at GPU list prices before CPU, memory, and startup costs. [Modal pricing](https://modal.com/pricing)
