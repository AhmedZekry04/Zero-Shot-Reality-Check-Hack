"""Repair a missing clause or an explicit tray exclusion; leave other instructions to v22.3."""
from functools import lru_cache
import re

from .assembly import AssemblyPlanner, Policy as PurePolicy
from .instruction_parser import KIT_SIZES

PART = r"(?:the |a |one )?(?:m(?P<size>\d+) )?(?P<kind>bolt|nut|washer)"
SEAT = (r"(?:the |a |its (?:own |matching )?)?(?:m(?P<seat_size>\d+) )?"
        r"(?P<seat>tray|bin|container|hole|bore|opening|(?:hex )?pocket|recess)")
PREP = r"(?:in|into|to|over)"
VERB = (r"(?:put|putting|place|placing|set|setting|move|moving|seat|seating|fit|fitting|"
        r"relocate|relocating|insert|inserting|transfer|transferring|lay|laying)")
CLAUSES = [re.compile(s) for s in (
    rf"{VERB} {PART} {PREP} {SEAT}", rf"{PART} (?:belongs|goes|should go|is) {PREP} {SEAT}",
    rf"{SEAT} gets {PART}", rf"(?:cover|covering) {SEAT} with {PART}")]
SEATS = dict.fromkeys(("tray", "bin", "container"), "tray") | dict.fromkeys(
    ("hole", "bore", "opening"), "hole") | dict.fromkeys(("pocket", "hex pocket", "recess"), "pocket")
JOINS = [(re.compile(s), reverse) for s, reverse in (
    (r"before (.+?), (.+)", True), (r"after (.+?), (.+)", False),
    (r"(.+?),? but (?:only after|not until|first) (.+)", True), (r"(.+?) after (.+)", True),
    (r"(.+?) before (.+)", False), (r"(?:begin|start) (?:by|with) (.+?); (?:end|finish) (?:by|with) (.+)", False),
    (r"(.+?) first[;,] (.+?) second", False),
    (r"(?:first )?(.+?)(?:,? then |[.;] (?:after that, |only then |next,? )?|, and | and )(.+)", False))]
MOVE = r"(?:transfer|put|place|move|send)"
TRAY = r"(?:in|into|to) the (?:tray|bin|container)"
K = r"(?P<kind>bolt|nut)"
M = r"(?:the )?m(?P<size>\d+)"
EXCLUDE = [re.compile(s) for s in (
    rf"{MOVE} (?:just |only )?one {K} {TRAY}: any (?P=kind) except {M}",
    rf"{MOVE} (?:just |only )?(?:one |the ){K} {TRAY},? (?:but not|except) {M}",
    rf"{MOVE} (?:any |the ){K} (?:except|that (?:is not|isn't)) {M} {TRAY}",
    rf"both {K}s are visible\. {M} (?:is to|must|should) stay put; the (?:remaining|other) (?P=kind) belongs {TRAY}",
    rf"{M} {K} (?:must|should|is to) stay put[.;] the (?:remaining|other) (?P=kind) belongs {TRAY}")]


def _binding(clause):
    for rule in CLAUSES:
        m = rule.fullmatch(clause)
        if not m:
            continue
        k, d = m["kind"], SEATS[m["seat"]]
        size, seat = (int(m[key]) if m[key] else None for key in ("size", "seat_size"))
        if ((size and size not in KIT_SIZES[k]) or (d == "tray" and seat) or
                (d == "pocket" and k != "nut") or (d == "hole" and k == "nut") or
                (d == "hole" and k == "washer" and not seat) or
                (clause.startswith(("cover ", "covering ")) and (k, d) != ("washer", "hole"))):
            return None
        return k, size, d, seat


@lru_cache(maxsize=128)
def _intent(text):
    if len(text) > 350:
        return None
    t = " ".join(text.lower().replace("’", "'").split()).removesuffix(".")
    for rule in EXCLUDE:
        m = rule.fullmatch(t)
        if m and int(m["size"]) in KIT_SIZES[m["kind"]]:
            return "exclude", m["kind"], int(m["size"])
    for rule, reverse in JOINS:
        m = rule.fullmatch(t)
        if m:
            a, b = map(_binding, m.groups())
            if a and b and a[0] != b[0]:
                return ("pair", b, a) if reverse else ("pair", a, b)
    return None


class RepairPlanner(AssemblyPlanner):
    def _plan(self, text, current, seats, *args, **kwargs):
        parse = super()._plan
        orig = parse(text, current, seats, *args, **kwargs)
        if len(orig) >= 2 or any(s.pose or s.on_part_id for s in orig):
            return orig
        intent = _intent(text)
        if not intent:
            return orig
        if intent[0] == "exclude":
            _, k, n = intent
            parts = [p for p in current if p.kind == k and p.size_mm in KIT_SIZES[k]]
            eligible = [p for p in parts if p.size_mm != n]
            if len(eligible) != 1 or not any(p.size_mm == n for p in parts):
                return orig
            moves = [(eligible[0], "tray", None)]
        else:
            moves = []
            for k, n, d, seat in intent[1:]:
                parts = [p for p in current if p.kind == k and p.size_mm in KIT_SIZES[k]
                         and (n is None or p.size_mm == n)]
                if len(parts) != 1:
                    return orig
                moves.append((parts[0], d, seat))
        pairs, clauses = [], []
        known = {s.seat_id for s in seats}
        for p, d, size in moves:
            n = size or p.size_mm
            seat = {"tray": "tray", "pocket": f"hex_m{n}", "hole": f"bore_m{n}"}[d]
            if seat not in known or (d != "tray" and p.kind != "washer" and n != p.size_mm):
                return orig
            pairs.append((p.part_id, seat))
            target = "the tray" if d == "tray" else f"the M{n} {d}"
            prep = "over" if p.kind == "washer" and d == "hole" else "in"
            clauses.append(f"place the M{p.size_mm} {p.kind} {prep} {target}")
        proposed = parse(", then ".join(clauses) + ".", current, seats, *args, **kwargs)
        if [s.pair for s in proposed] != pairs or any(s.pose or s.on_part_id for s in proposed):
            return orig
        return proposed


class Policy(PurePolicy):
    def _initialize(self, perception):
        super()._initialize(perception)
        self.planner = RepairPlanner(perception)
