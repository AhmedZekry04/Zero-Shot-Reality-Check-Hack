"""Turn language and perceived current/goal landmarks into an ordered manipulation plan."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import dist
import re

Point = tuple[float, float, float]
MIN_GOAL_MOTION_M = 0.02

_VERB = r"(?:pick\s+up|put|place|drop|move|set|carry|insert|seat(?:ing)?|lay|slide|cent(?:er|re)|stand|leave)"
_CLAUSE_BREAK = re.compile(
    rf"[.;]|\bthen\b|\bbefore\b|\band(?=\s+(?:{_VERB}\s+)?(?:the|a|an)\b)"
)
_PART = re.compile(r"\b(bolts?|nuts?|washers?)\b")
_SIZE = re.compile(r"\bm\s*(\d+)(?:\s*[x×]\s*(\d+))?\b")
_TRAY_REF = re.compile(r"\b(?:near(?:er|est)|closest)\s+(?:to\s+)?(?:the\s+)?tray\b")
_SUPPORT = re.compile(r"\b(?:down|around|onto|on)\s+((?:the |an? )?[^,]*?\bbolt)\b")


@dataclass(frozen=True)
class PartObservation:
    part_id: str
    kind: str
    size_mm: int
    position: Point
    length_mm: int | None = None


@dataclass(frozen=True)
class SeatObservation:
    seat_id: str
    kind: str  # tray, hole_vertical, hex_pocket
    size_mm: int | None  # matching fastener's nominal size, not physical bore diameter
    position: Point


@dataclass(frozen=True)
class PlanStep:
    part_id: str
    target_seat_id: str  # empty for a goal supported by a freestanding part
    on_part_id: str = ""
    pose: str = ""
    used_goal: bool = False

    @property
    def pair(self) -> tuple[str, str]:
        return self.part_id, self.target_seat_id


def _best(items, key, *, largest=False):
    if not items:
        return []
    extreme = (max if largest else min)(key(item) for item in items)
    return [item for item in items if abs(key(item) - extreme) <= 1e-9]


def _parts(subject, context, parts, tray):
    match = _PART.search(subject)
    if match:
        parts = [p for p in parts if p.kind == match[1].rstrip("s")]
    size = _SIZE.search(subject)
    if size:
        parts = [p for p in parts if p.size_mm == int(size[1]) and
                 (not size[2] or p.length_mm == int(size[2]))]
    if _TRAY_REF.search(context):
        return _best(parts, lambda p: dist(p.position[:2], tray.position[:2])) if tray and len(parts) >= 2 else []
    if re.search(r"\b(?:shorter|shortest|longer|longest)\b", subject):
        measured = [p for p in parts if p.length_mm is not None]
        return _best(measured, lambda p: p.length_mm, largest="long" in subject) if len(measured) >= 2 else []
    if re.search(r"\b(?:smaller|smallest|larger|largest)\b", subject):
        return _best(parts, lambda p: p.size_mm, largest="larg" in subject) if len(parts) >= 2 else []
    return list(parts)


def _seat_candidates(context, part, seats):
    if re.search(r"\btray\b", context):
        kind = "tray"
    elif re.search(r"\bpockets?\b", context):
        kind = "hex_pocket"
    elif re.search(r"\b(?:holes?|bores?)\b", context):
        kind = "hole_vertical"
    else:
        return [s for s in seats if s.kind in
                ("tray", "hex_pocket" if part.kind == "nut" else "hole_vertical")], False
    candidates = [s for s in seats if s.kind == kind]
    if re.search(r"\b(?:smallest|largest)\b", context):
        sized = [s for s in candidates if s.size_mm is not None]
        return _best(sized, lambda s: s.size_mm, largest="largest" in context), True
    size = _SIZE.search(context)
    if size:
        return [s for s in candidates if s.size_mm == int(size[1])], True
    if re.search(r"\bmatch\w*\b|\bits (?:own )?(?:hole|(?:hex )?pocket)\b", context):
        return [s for s in candidates if s.size_mm == part.size_mm], True
    return candidates, True


def _clauses(instruction):
    active = False
    for text in _CLAUSE_BREAK.split(instruction.lower()):
        text = text.strip(" ,")
        verb = re.match(rf"^({_VERB})\b", text)
        if verb:
            active = True
            text = text[verb.end():].strip()
        elif not active or not re.match(r"^(?:the|a|an)\s+", text):
            continue
        match = _PART.search(text)
        pronoun = re.match(r"^it\b", text)
        if pronoun and (not match or pronoun.end() < match.start()):
            match = pronoun
        if match:
            subject, context = text[:match.end()], text[match.end():]
            yield verb[0] if verb else "", subject, context


def _goal_part(candidates, goal, motion):
    moved = [part for part in candidates if part.part_id in goal
             and dist(part.position, goal[part.part_id].position) >= MIN_GOAL_MOTION_M
             and motion.get(part.part_id) is not False]
    confirmed = [part for part in moved if motion.get(part.part_id) is True]
    selected = confirmed or moved
    return selected[0] if len(selected) == 1 else None


def parse_instruction(
    instruction: str,
    current: Sequence[PartObservation],
    seats: Sequence[SeatObservation],
    goal: Sequence[PartObservation] = (),
    *,
    goal_motion: dict[str, bool] | None = None,
    require_complete: bool = False,
) -> list[PlanStep]:
    """Resolve explicit references first, then use goal poses and pixel evidence for ambiguity."""
    motion = {} if goal_motion is None else goal_motion
    tray = next((seat for seat in seats if seat.kind == "tray"), None)
    clauses = list(_clauses(instruction))
    excluded = set()
    for verb, subject, context in clauses:
        if verb == "leave" and re.search(r"\b(?:out|untouched|alone)\b", context):
            excluded.update(p.part_id for p in _parts(subject, context, current, tray))
    goal_by_id = {part.part_id: part for part in goal}
    steps: list[PlanStep] = []
    used = set(excluded)
    required = 0
    for verb, subject, context in clauses:
        if verb == "leave" and re.search(r"\b(?:out|untouched|alone)\b", context):
            continue
        required += 1
        context_without_ref = _TRAY_REF.sub("", context)
        candidates = [p for p in _parts(subject, context, current, tray) if p.part_id not in used]
        explicit_part = bool(_PART.search(subject)) and len(candidates) == 1
        part = candidates[0] if explicit_part else _goal_part(candidates, goal_by_id, motion)
        if part is None:
            continue
        goal_position = goal_by_id[part.part_id].position if part.part_id in goal_by_id else None
        used_goal = not explicit_part
        support = _SUPPORT.search(context_without_ref) if part.kind == "washer" else None
        through = bool(re.search(r"\bthrough (?:it|(?:the )?washer)\b", context_without_ref))
        on, seat_id = "", ""
        if support:
            bases = _parts(support[1], "", current, tray)
            if len(bases) != 1:
                continue
            on = bases[0].part_id
        else:
            previous = steps[-1] if steps else None
            if through and previous is None:
                continue
            if previous and (through or re.search(r"\bthat (?:hole|pocket|tray)\b", context_without_ref)):
                seat_id = previous.target_seat_id
                on = previous.part_id if through else ""
            if not seat_id:
                targets, explicit_seat = _seat_candidates(context_without_ref, part, seats)
                if explicit_seat and len(targets) == 1:
                    seat_id = targets[0].seat_id
                elif goal_position is not None and (used_goal or _goal_part([part], goal_by_id, motion)):
                    closest = _best(targets, lambda s: dist(s.position[:2], goal_position[:2]))
                    if len(closest) == 1:
                        seat_id, used_goal = closest[0].seat_id, True
            if not seat_id:
                continue
        pose = "standing" if verb == "stand" else ""
        steps.append(PlanStep(part.part_id, seat_id, on, pose, used_goal))
        used.add(part.part_id)
    return [] if require_complete and len(steps) != required else steps
