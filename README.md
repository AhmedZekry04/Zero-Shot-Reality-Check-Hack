# Team Zero-Shot — Reality Check policy

Camera-only assembly policy (`policy.precedence:Guarded`, schema v3):

1. Calibrates the side cameras at HOME and fits the fixture and its seats (wrist refinement ~1 mm).
2. Surveys the bench from two palm-down poses and builds a part inventory from the wrist camera
   (`policy/topdown.py`): every part blob is measured in millimetres with the exact wrist camera model and
   classified against the kit dimensions (bolt length/head, nut six-fold outline, washer ring).
3. Parses the instruction into part → seat steps. Only when the v22.3 parser has fewer than two steps,
   the wrapper checks for a fully recognized pair of clauses or an explicit tray exclusion. Any repair
   must bind unique visible parts and known seats and pass back through the original parser. Otherwise
   the original plan is used, unchanged.
4. For two distinct supported placements, checks whether their order is specified. Explicit priority cues
   are handled directly. Otherwise a rank-16 FLAN-T5-small LoRA classifier scores A-first, B-first
   or unspecified using both A/B role assignments. Only consistent predictions with at least 0.90
   confidence can change the schedule. Abstention or no required order keeps the original schedule.
   The classifier cannot add operations, change seats or command the arm.
5. Executes shared manipulation skills with analytic UR12e kinematics, choosing the carry orientation that keeps
   J1/J3 and the safety box clear; every chunk passes a flange-speed and safety-box guard (`policy/skills.py`).

Build **one** offline weights snapshot. Keep the complete [original perception snapshot](https://huggingface.co/Dyst0/zero-shot-rc-perception/tree/4c3ec10da45221edd914dddee27243423cf53e50)
at its root. Add the seven base files (`config.json`, `generation_config.json`, `model.safetensors`,
`special_tokens_map.json`, `spiece.model`, `tokenizer.json`, `tokenizer_config.json`) from
[FLAN-T5-small](https://huggingface.co/google/flan-t5-small/tree/0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab)
under `language/base/`. Add `adapter_model.safetensors` and `adapter_config.json` from the selected
precedence kit under `order/adapter/`. No other language adapter is used.

Expected SHA-256: `495fa51e204676f1a857a9fc13c4c89f3f5ba9f480b898cebca02add25e6d749`
(base model), `b563fafcab46a4af26dc604a5d452febeb0bf80a5db2f68a3a659051a148ef8b`
(adapter model). Keep weights out of the code repository. The class does not download weights at runtime.
Use `policy.repair:Policy` with the original perception weights for the deterministic fallback,
or `policy.assembly:Policy` for pure v22.3.
