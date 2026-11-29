"""Experimental goal-conditioned selector. The default manifest still loads the assembly policy."""
from dataclasses import replace
import os
from pathlib import Path
import re

import numpy as np
from safetensors.numpy import load_file

from .assembly import AssemblyPlanner, Policy as PurePolicy
from .goal_appearance import features
from .instruction_parser import KIT_SIZES, PlanStep
from .pose_estimator import frame_triplet


class GroundedPlanner(AssemblyPlanner):
    def _sequence(self, obs):
        self.home = frame_triplet(obs["images"])[[0, 2]]
        self.goal = frame_triplet(obs["goal"])[[0, 2]]
        self.joints = obs["proprio"]["joint_pos"]
        return (yield from super()._sequence(obs))

    def source(self, part):
        return features(self.home, self.goal, self.perception.rig(self.joints)[[0, 2]],
                        np.asarray(part.position), {"bolt": .027, "nut": .019, "washer": .020}[part.kind])

    def changed(self, part):
        x = self.source(part)
        if x is None:
            return None
        if self.coef is None:
            # The smaller of the two views' fractions of strongly changed central pixels.
            return float(x[5])
        return float(1 / (1 + np.exp(-np.clip(np.dot(x, self.coef) + self.bias, -40, 40))))

    def _plan(self, text, current, seats, *args, **kwargs):
        steps = super()._plan(text, current, seats, *args, **kwargs)
        parts = {p.part_id: p for p in current}
        dests = {s.seat_id for s in seats}
        phrase = text.lower().replace("’", "'")
        excluded = {int(x) for x in re.findall(r"\b(?:not|isn't)\s+(?:the\s+)?m\s*(\d+)\b", phrase)}
        named = {int(x) for x in re.findall(r"\bm\s*(\d+)\b", phrase)} - excluded
        def allowed(p):
            return p.size_mm not in excluded and (not named or p.size_mm in named)
        # An exclusion may leave the parser with no plan (or both candidates). Never infer
        # the action or destination from pixels: require one explicit, singular tray move.
        if len(steps) != 1 and "tray" in dests:
            kinds = {k for k in KIT_SIZES if re.search(rf"\b{k}s?\b", phrase)}
            if (len(kinds) == 1 and re.search(r"\b(?:tray|bin)\b", phrase)
                    and re.search(r"\b(?:move|put|place|drop|transfer)\s+(?:the\s+)?", phrase)
                    and re.search(r"\b(?:not the|isn't|alone|untouched)\b", phrase)
                    and not re.search(r"\b(?:both|all|each|then|first|before|after|standing|upright|hole|pocket|do not|don't|never)\b", phrase)
                    and all(s.target_seat_id == "tray" and not s.pose and not s.on_part_id for s in steps)):
                kind = next(iter(kinds))
                candidates = [(self.changed(p), p) for p in current if p.kind == kind and p.size_mm in KIT_SIZES[kind]]
                if len(candidates) >= 2 and all(v is not None for v, _ in candidates):
                    primary = [p for v, p in candidates if v >= self.high]
                    if (len(primary) == 1 and allowed(primary[0])
                            and all(v <= self.low for v, p in candidates if p != primary[0])):
                        return [PlanStep(primary[0].part_id, "tray", used_goal=True)]
        out = []
        for step in steps:
            p = parts.get(step.part_id)
            if p is not None and not step.on_part_id:
                # Only repair a physically impossible nut→bore plan with an explicit destination.
                if p.kind == "nut" and step.target_seat_id.startswith("bore"):
                    dest = None
                    if re.search(r"\b(?:pocket|seat)\s+(?:the\s+)?(?:m\d+\s+)?nut\b", text, re.I):
                        dest = f"hex_m{p.size_mm}"
                    elif re.search(r"\btray\s+(?:the\s+)?(?:m\d+\s+)?nut\b", text, re.I):
                        dest = "tray"
                    if dest in dests:
                        step = replace(step, target_seat_id=dest)
                # A single tray move has no seat-size coupling. Rank same-kind task parts only.
                if len(steps) == 1 and step.target_seat_id == "tray" and not step.pose:
                    others = [q for q in current if q.kind == p.kind and q.part_id != p.part_id
                              and q.size_mm in KIT_SIZES.get(p.kind, ())]
                    if others:
                        original = self.changed(p)
                        ranked = [(self.changed(q), q) for q in others]
                        high = [q for prob, q in ranked if prob is not None and prob >= self.high]
                        if (original is not None and original <= self.low and len(high) == 1 and allowed(high[0])
                                and all(v is not None and v <= self.low for v, q in ranked if q != high[0])):
                            step = replace(step, part_id=high[0].part_id, used_goal=True)
            out.append(step)
        return out


class RulePolicy(PurePolicy):
    def _initialize(self, perception):
        super()._initialize(perception)
        self.planner = GroundedPlanner(perception)
        self.planner.coef = None
        self.planner.low, self.planner.high = .08, .36


class Policy(RulePolicy):
    def _initialize(self, perception):
        super()._initialize(perception)
        state = load_file(Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "grounding" / "source.safetensors")
        w, b, thresholds = (state[k] for k in ("weight", "bias", "thresholds"))
        if (w.shape != (30,) or b.shape != (1,) or thresholds.shape != (2,) or
                not np.isfinite(np.r_[w, b, thresholds]).all() or not 0 <= thresholds[0] < thresholds[1] <= 1):
            raise ValueError("invalid grounding classifier weights")
        self.planner.coef, self.planner.bias = w, float(b[0])
        self.planner.low, self.planner.high = thresholds
