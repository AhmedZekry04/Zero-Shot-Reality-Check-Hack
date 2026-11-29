# Team Zero-Shot — Reality Check policy

Camera-only assembly policy (`policy.assembly:Policy`, schema v3):

1. Calibrates the side cameras at HOME and fits the fixture and its seats (wrist refinement ~1 mm).
2. Surveys the bench from two palm-down poses and builds a part inventory from the wrist camera
   (`policy/topdown.py`): every part blob is measured in millimetres with the exact wrist camera model and
   classified against the kit dimensions (bolt length/head, nut six-fold outline, washer ring).
3. Parses the instruction (size/position words, order) into part → seat steps.
4. Executes shared manipulation skills with analytic UR12e kinematics, choosing the carry orientation that keeps
   J1/J3 and the safety box clear; every chunk passes a flange-speed and safety-box guard (`policy/skills.py`).

Weights (`pose.json`, `pose.safetensors`, `bench_calibration.safetensors`) load from `/weights` only.

## How to run

The policy is served by the official Reality Check runtime (`rc-policy` image, HTTP contract v0, schema v3); the entry
point is `policy.assembly:Policy` (see `manifest.json`).

1. **Weights.** Download the model snapshot from Hugging Face
   [`Dyst0/zero-shot-rc-perception`](https://huggingface.co/Dyst0/zero-shot-rc-perception)
   (revision `4c3ec10da45221edd914dddee27243423cf53e50`) into a local directory, e.g. `./weights`:

   ```sh
   huggingface-cli download Dyst0/zero-shot-rc-perception --revision 4c3ec10da45221edd914dddee27243423cf53e50 --local-dir weights
   ```

2. **Self-test** (checks the contract, loads the weights, runs sample observations) in the judged image:

   ```sh
   docker run --rm --gpus all -v "$PWD":/submission:ro -v "$PWD/weights":/weights:ro -w /submission \
     --entrypoint python ghcr.io/lucasucal/rc-policy:v13 scripts/selftest.py --weights /weights
   ```

3. **Serve the policy** for the evaluator / practice runner (port 8080):

   ```sh
   docker run --rm --gpus all -p 8080:8080 -v "$PWD":/submission:ro -v "$PWD/weights":/weights:ro \
     ghcr.io/lucasucal/rc-policy:v13
   ```

   Then point the Reality Check practice runner at `http://localhost:8080`.

4. **Evaluation harness** (batch repetitions in the judged image on Modal or locally, task packs, A/B switches): see the
   [`harness` branch](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack/tree/harness).

## Behaviour switches

All behaviour is set by `ZS_*` environment variables with defaults in the module headers (`policy/assembly.py`).
The shipped defaults are the tuned configuration. Highlights:

- Fast motion with safe phases: fast carries and wrist turns; lay-down, tip-over, bench lift and part-onto-part
  placements run at conservative speed.
- Bolts into holes: released with the tip ~30 mm inside the bore; a hover fixture refine that slides more than 5 mm
  while a head-gripped bolt hangs in view is rejected; M16 bolts get segmented tip-pivot straightening.
- Nuts into hex pockets: wrist-camera flat alignment with an eased release.
- Recoveries: a standing bolt is tipped over first; a stalled carry retries another yaw; a bolt left on the bench is
  re-grasped; missing parts trigger a search.

## Results

Best official score **89.47** (engine-v2, run #399, commit `3ffca61c17ef86a68323f5129e9239c7f070d5a3` = v22.5, weights
revision `4c3ec10d`): bolt_to_tray 106.03, bolt_and_nut_to_fixture 83.27, hidden 83.72 / 95.77 / 90.19 / 81.27.
Progression: v1 7.2, v10 75.3, v14 84.0, v22.1 85.3, v22.3 89.4, v22.5 89.5. The head of this branch is a later
experimental build (v22.7); check out the commit above to reproduce the best score.

Team one-pager: [docs/team-zero-shot-one-pager.pdf](docs/team-zero-shot-one-pager.pdf) (LaTeX source alongside).
