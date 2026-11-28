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
