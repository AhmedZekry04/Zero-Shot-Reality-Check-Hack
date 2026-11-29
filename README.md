# Team Zero-Shot — Reality Check policy

Camera-only assembly policy (`policy.repair:Policy`, schema v3):

1. Calibrates the side cameras at HOME and fits the fixture and its seats (wrist refinement ~1 mm).
2. Surveys the bench from two palm-down poses and builds a part inventory from the wrist camera
   (`policy/topdown.py`): every part blob is measured in millimetres with the exact wrist camera model and
   classified against the kit dimensions (bolt length/head, nut six-fold outline, washer ring).
3. Parses the instruction into part → seat steps. Only when the v22.3 parser has fewer than two steps,
   the wrapper checks for a fully recognized pair of clauses or an explicit tray exclusion. Any repair
   must bind unique visible parts and known seats and pass back through the original parser. Otherwise
   the original plan is used, unchanged.
4. Executes shared manipulation skills with analytic UR12e kinematics, choosing the carry orientation that keeps
   J1/J3 and the safety box clear; every chunk passes a flange-speed and safety-box guard (`policy/skills.py`).

Use the complete [original perception snapshot](https://huggingface.co/Dyst0/zero-shot-rc-perception/tree/4c3ec10da45221edd914dddee27243423cf53e50)
at `/weights`, unchanged. No language model or new weights are required. To disable the repair,
restore `policy.assembly:Policy` as the manifest entry point.
