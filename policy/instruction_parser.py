"""Turn language and perceived current/goal landmarks into an ordered manipulation plan."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import dist
import re

Point = tuple[float, float, float]
MIN_GOAL_MOTION_M = 0.02

_VERB = r"(?:pick\s+up|put|place|drop|move|set|carry|insert|seat(?:ing)?|lay|slide|cent(?:er|re)|stand|leave|fit|push|lower|return|transfer|bring|take|position|get|thread|stack|mount|sit|plug|load|grab|lift|nest|seat|deposit|store)"
_CLAUSE_BREAK = re.compile(
    rf"[.;]|\bthen\b|\bbefore\b|\bfollowed by\b|\band(?=\s+(?:{_VERB}\s+)?(?:the|a|an|both|each|all|its|their)\b)"
)
_SIZE = re.compile(r"\bm\s*(\d+)(?:\s*[x×]\s*(\d+))?\b")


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


# The kit (RULES "The parts"): task parts are these sizes; smaller nuts and washers (M12-M20) are clutter.
KIT_SIZES = {"bolt": (16, 24, 30), "nut": (24, 30, 36), "washer": (33,)}
_KIND = re.compile(r"\b(bolts?|nuts?|washers?|screws?|rings?|spacers?)\b")
_PRONOUN = re.compile(r"\b(?:it|one|ones|other|others|remaining|them|both)\b")
_PLURAL = re.compile(r"\b(?:both|each|every|all|two|three|their|them)\b|\b(?:bolts|nuts|washers|screws|rings|spacers)\b")
_SMALL = re.compile(r"\b(?:small(?:er|est)?|little|tin(?:y|ier|iest)|narrow(?:er|est)?|thin(?:ner|nest)?|light(?:er|est))\b")
_LARGE = re.compile(r"\b(?:larg(?:e|er|est)|big(?:ger|gest)?|wid(?:e|er|est)|thick(?:er|est)?|heav(?:y|ier|iest))\b")
_SHORT = re.compile(r"\bshort(?:er|est)?\b")
_LONG = re.compile(r"\blong(?:er|est)?\b")
_NEAR_TRAY = re.compile(r"\b(?:near(?:er|est)?|clos(?:e|er|est)|next)\s+(?:to\s+)?(?:the\s+)?tray\b")
_FAR_TRAY = re.compile(r"\b(?:far(?:ther|thest)?|fur(?:ther|thest)|away)\s+(?:away\s+)?(?:from\s+)?(?:the\s+)?tray\b")
_TRAY = re.compile(r"\b(?:tray|bin)\b")
_POCKET = re.compile(r"\b(?:pockets?|recess(?:es)?|sockets?|slots?|hex(?:agonal)? (?:holes?|cavit(?:y|ies)))\b")
_HOLE = re.compile(r"\b(?:holes?|bores?|openings?)\b")
_STANDING = re.compile(r"\b(?:standing|stand(?:s)?\s+up|upright|on its head|head[\s-]down|shank[\s-]up|vertical(?:ly)?)\b")
_OWN = re.compile(r"\bmatch\w*\b|\b(?:its|their) (?:own )?\b|\bown\b|\bcorrect\b|\bright\b|\bfits?\b")
_LEAVE = re.compile(r"\b(?:out|untouched|alone|where (?:it|they) (?:is|are)|in place)\b")
_NO_MOVE = re.compile(r"\b(?:do not|don't|never)\s+(?:move|touch)\b")
_THROUGH = re.compile(r"\bthrough\s+(?:it|(?:the\s+)?washer)\b")
_THAT_SEAT = re.compile(r"\b(?:that|the same)\s+(?:hole|bore|pocket|tray)\b")
_SUPPORT_WORDS = re.compile(r"\b(?:down|around|onto|on|over|on to)\b")


def _kind(word):
    word = word.rstrip("s")
    return {"screw": "bolt", "ring": "washer", "spacer": "washer"}.get(word, word)


def _clauses(instruction):
    """(verb, subject, context, kind, plural) per clause; `kind` is None for a pronoun subject."""
    active = False
    text = instruction.lower().replace(",", " , ")
    for raw in _CLAUSE_BREAK.split(text):
        clause = re.sub(r"\s+", " ", raw).strip(" ,")
        clause = re.sub(r"^(?:and|first|finally|next|also|lastly)\s+", "", clause)
        verb = re.match(rf"^({_VERB})\b", clause)
        if verb:
            active = True
            clause = clause[verb.end():].strip()
        elif not active or not re.match(r"^(?:the|a|an|both|each|all|its|their|it|one|other)\b", clause):
            continue
        noun = _KIND.search(clause)
        pronoun = _PRONOUN.search(clause)
        if pronoun and (not noun or pronoun.start() < noun.start()) and not re.match(
                r"^(?:both|all|each)\s", clause[pronoun.start():] if noun else ""):
            head = pronoun
            if noun and noun.start() - pronoun.end() <= 12:  # "the other nut", "both nuts"
                head = noun
        else:
            head = noun
        if head is None:
            continue
        subject, context = clause[:head.end()], clause[head.end():]
        kind = _kind(noun[1]) if noun and head is noun else None
        selective = (_SMALL, _LARGE, _SHORT, _LONG, _NEAR_TRAY, _FAR_TRAY)
        plural = (bool(_PLURAL.search(subject)) and not re.search(r"\b(?:it|one|other)\b|\bof the\b", subject)
                  and not any(r.search(subject) or r.search(context[:24]) for r in selective))
        yield (verb[1] if verb else ""), subject, context, kind, plural


def _referents(subject, context, kind, parts, tray):
    """Parts the noun phrase can mean, narrowed by size words and position; clutter only if nothing else."""
    pool = [p for p in parts if p.kind == kind]
    size = _SIZE.search(subject)
    if size:
        exact = [p for p in pool if p.size_mm == int(size[1]) and (not size[2] or p.length_mm == int(size[2]))]
        if exact or int(size[1]) not in KIT_SIZES.get(kind, ()):
            return exact
        # a kit size the task must contain but none read that size (sizing can slip a step): the closest one
        return _best(pool, lambda p: abs(p.size_mm - int(size[1]))) if pool else []
    kit = [p for p in pool if p.size_mm in KIT_SIZES.get(kind, ())]
    pool = kit or pool
    if tray is not None and (_NEAR_TRAY.search(context) or _FAR_TRAY.search(context)):
        return _best(pool, lambda p: dist(p.position[:2], tray.position[:2]), largest=bool(_FAR_TRAY.search(context)))
    if _SHORT.search(subject) or _LONG.search(subject):
        return _best(pool, lambda p: (p.length_mm or p.size_mm * 3), largest=bool(_LONG.search(subject)))
    if _SMALL.search(subject) or _LARGE.search(subject):
        return _best(pool, lambda p: p.size_mm, largest=bool(_LARGE.search(subject)))
    return pool


def _own_seat(part, kind, seats):
    if part.kind == "washer" and kind == "hole_vertical":
        return None
    fits = [s for s in seats if s.kind == kind and s.size_mm == part.size_mm]
    return fits[0] if len(fits) == 1 else None


def _natural_kind(part):
    return {"nut": "hex_pocket", "bolt": "hole_vertical"}.get(part.kind, "tray")


def _seat_for(part, context, seats, parts, tray):
    """(seat, explicit) for the destination words in `context`; seat None when they do not resolve."""
    if _TRAY.search(_NEAR_TRAY.sub("", _FAR_TRAY.sub("", context))):
        return tray, True
    kind = "hex_pocket" if _POCKET.search(context) else "hole_vertical" if _HOLE.search(context) else None
    if kind is None:
        return None, False
    candidates = [s for s in seats if s.kind == kind]
    size = _SIZE.search(context)
    if size:
        fits = [s for s in candidates if s.size_mm == int(size[1])]
        return (fits[0] if len(fits) == 1 else None), True
    seat_word = (_POCKET if kind == "hex_pocket" else _HOLE).search(context)
    before_seat = context[:seat_word.start()]
    sized = [s for s in candidates if s.size_mm is not None]
    if _SMALL.search(before_seat) or _LARGE.search(before_seat):
        best = _best(sized, lambda s: s.size_mm, largest=bool(_LARGE.search(before_seat)))
        return (best[0] if len(best) == 1 else None), True
    after = context[seat_word.end():]
    other = _KIND.search(after)
    if part.kind == "washer" and other and _kind(other[1]) == "bolt":  # "the hole that matches the larger bolt"
        bolts = _referents(after[:other.end()], after[other.end():], "bolt", parts, tray)
        if len(bolts) == 1:
            return _own_seat(bolts[0], kind, seats) or None, True
    if part.kind == "washer":
        bolts = [p for p in parts if p.kind == "bolt" and p.size_mm in KIT_SIZES["bolt"]]
        if len(bolts) == 1:  # "over the hole" with one bolt in the scene: the hole it will go through
            return _own_seat(bolts[0], kind, seats), True
        return None, True
    return _own_seat(part, kind, seats), True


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
    confidence: dict[str, float] | None = None,
) -> list[PlanStep]:
    """Resolve each clause's part(s) and destination.

    Explicit words first (kind, size, comparatives, position, seat words); then the goal views; then the
    most plausible reading (marked `used_goal`). Doing nothing scores 0, so an ambiguous reference still
    yields a step: a kit part over clutter, the part's own seat, the previous clause's destination."""
    motion = {} if goal_motion is None else goal_motion
    tray = next((seat for seat in seats if seat.kind == "tray"), None)
    goal_by_id = {part.part_id: part for part in goal}
    clauses = list(_clauses(instruction))
    used = set()
    for verb, subject, context, kind, _ in clauses:
        if (verb == "leave" and _LEAVE.search(context)) or _NO_MOVE.search(subject):
            if kind:
                used.update(p.part_id for p in _referents(subject, context, kind, current, tray))
    steps: list[PlanStep] = []
    previous = None  # (kind, seat kind or "tray", own?) of the last resolved clause
    for verb, subject, context, kind, plural in clauses:
        if (verb == "leave" and _LEAVE.search(context)) or _NO_MOVE.search(subject):
            continue
        if kind is None:  # "it", "the smaller one", "the other"
            if not steps:
                continue
            kind = next(p.kind for p in current if p.part_id == steps[-1].part_id) if any(
                p.part_id == steps[-1].part_id for p in current) else None
            if kind is None:
                continue
            if re.match(r"^it\b", subject.strip()) and not _SMALL.search(subject) and not _LARGE.search(subject):
                continue  # "pick up the X and place it ..." is folded into the clause that names X
        candidates = [p for p in _referents(subject, context, kind, current, tray) if p.part_id not in used]
        guessed = False
        if not plural and len(candidates) > 1 and confidence:
            top = max(confidence.get(p.part_id, 0.0) for p in candidates)
            candidates = [p for p in candidates if confidence.get(p.part_id, 0.0) >= top - 0.07]
        if not plural and len(candidates) > 1:
            chosen = _goal_part(candidates, goal_by_id, motion)
            guessed = True
            if chosen is None:
                chosen = max(candidates, key=lambda p: p.size_mm)
            candidates = [chosen]
        if not candidates:
            continue
        support_match = None
        if kind == "washer" and not (_TRAY.search(context) or _HOLE.search(context) or _POCKET.search(context)):
            sw = _SUPPORT_WORDS.search(context)
            noun = _KIND.search(context)
            if sw and noun and _kind(noun[1]) == "bolt" and sw.start() < noun.start():
                support_match = (context[sw.end():noun.end()], context[noun.end():])
        through = bool(_THROUGH.search(context))
        pose = "standing" if (verb == "stand" or _STANDING.search(context)) else ""
        for part in candidates:
            seat_id, on, explicit_seat = "", "", False
            if support_match:
                bases = [p for p in _referents(support_match[0], support_match[1], "bolt", current, tray)]
                if len(bases) != 1:
                    bases = [b for b in current if b.kind == "bolt"]
                    if not bases:
                        continue
                    bases = [max(bases, key=lambda b: b.size_mm)]
                on = bases[0].part_id
            elif through and steps:
                seat_id, on = steps[-1].target_seat_id, steps[-1].part_id
            elif _THAT_SEAT.search(context) and steps:
                seat_id = steps[-1].target_seat_id
            else:
                seat, explicit_seat = _seat_for(part, context, seats, current, tray)
                if seat is None and not explicit_seat and previous is not None:
                    # "..., then the bolt": the previous destination, as this part's own seat of that kind
                    seat = tray if previous == "tray" else _own_seat(part, previous, seats)
                if seat is None and part.part_id in goal_by_id:
                    targets = [s for s in seats if s.kind in ("tray", _natural_kind(part))]
                    gp = goal_by_id[part.part_id].position
                    if dist(part.position, gp) >= MIN_GOAL_MOTION_M:
                        closest = _best(targets, lambda s: dist(s.position[:2], gp[:2]))
                        seat = closest[0] if len(closest) == 1 else None
                        guessed = guessed or seat is not None
                if seat is None and not explicit_seat:
                    seat = tray if _natural_kind(part) == "tray" else _own_seat(part, _natural_kind(part), seats)
                    guessed = True
                if seat is None:
                    continue
                seat_id = seat.seat_id
            step_pose = pose if (pose and part.kind == "bolt" and seat_id == "tray") else ""
            steps.append(PlanStep(part.part_id, seat_id, on, step_pose, guessed))
            used.add(part.part_id)
            seat_kind = next((s.kind for s in seats if s.seat_id == seat_id), None)
            previous = "tray" if seat_id == "tray" else seat_kind
    return steps
