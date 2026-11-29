"""Hill-climbing benchmark for the rule parser: generated in-style instructions (public-pool style: parts
named by kind, size or position; every engine goal type; one or two placements, ordered or not) with known
plans, on random scenes with clutter. Two disjoint vocabularies: `tune` (iterate on it) and `holdout`
(verbs, seat phrases, connectives and frames never used while tuning) to measure generalisation.

    PYTHONPATH=. python tools/parser_bench.py [--split tune|holdout|both] [--n 800] [--show 40]
"""
import argparse
from collections import Counter, defaultdict
import random

from policy.instruction_parser import PartObservation, parse_instruction
from tools.parser_cases import SEATS

TRAY = (0.62, -0.05)
BOLTS = [(16, 50), (24, 70), (30, 100)]
NUTS = [24, 30, 36]
CLUTTER = [("nut", s) for s in (12, 16, 20)] + [("washer", s) for s in (12, 16, 20)]

V = {  # vocabulary: (tune, holdout)
    "tray_verb": (["put", "place", "move", "drop", "carry", "transfer", "bring"], ["set", "stow", "relocate", "deposit", "pop"]),
    "hole_verb": (["insert", "put", "place", "seat", "slide", "push"], ["lower", "fit", "drop", "plug", "slot", "guide", "stick"]),
    "pocket_verb": (["seat", "put", "place", "set", "press"], ["fit", "drop", "slot", "nest", "lower", "settle"]),
    "over_verb": (["lay", "place", "put", "center", "set"], ["rest", "align", "position", "centre", "drop"]),
    "onto_verb": (["slide", "put", "place", "drop", "thread"], ["slip", "lower", "fit", "guide"]),
    "stand_verb": (["stand", "place", "put", "set"], ["stand", "position", "leave"]),
    "tray": (["in the tray", "into the tray", "to the tray", "over to the tray", "down in the tray"],
             ["inside the tray", "in the bin", "into the bin", "onto the tray"]),
    "hole": (["into its hole", "into its matching hole", "into the hole that matches its size", "in its hole",
              "into the hole that fits it", "into its own hole"],
             ["into the correct hole", "into the hole of the same size", "into its bore", "into the matching bore",
              "into the hole sized for it", "into the right hole"]),
    "pocket": (["in its hex pocket", "into its matching hex pocket", "in the hex pocket that matches its size",
                "into its pocket", "in its own pocket", "in the hex pocket that fits it"],
               ["into the correct hex pocket", "into its hexagonal pocket", "into the matching hex recess",
                "in the pocket of the same size", "into its hex socket", "in the right pocket"]),
    "stand": (["on its head in the tray", "upright in the tray, head down", "in the tray standing on its head"],
              ["in the tray with its shank pointing up", "head-down in the tray", "vertically in the tray, on its head"]),
    "small": (["smaller", "little"], ["thinner", "narrower"]),
    "large": (["larger", "bigger"], ["wider", "thicker", "heavier"]),
    "smallest": (["smallest"], ["tiniest", "narrowest"]),
    "largest": (["largest", "biggest"], ["widest", "heaviest"]),
    "middle": (["medium", "middle-sized"], ["mid-sized", "second-largest", "medium-sized"]),
    "near": (["nearer the tray", "closest to the tray", "nearest the tray"], ["closer to the tray", "next to the tray"]),
    "far": (["farther from the tray", "farthest from the tray"], ["further from the tray", "furthest from the tray"]),
    "size": (["M{s}", "M{s}"], ["{s} mm", "M{s}-sized", "{s}mm"]),
    "pickup": (["Pick up {ref} and {verb} it {dest}."], ["Take {ref} and {verb} it {dest}.", "Grab {ref} and {verb} it {dest}."]),
}
WILD = {  # third split: everything above plus forms written after the parser was tuned on tune/holdout
    "tray_verb": ["return", "take", "shift", "lift"],
    "hole_verb": ["sink", "place", "install", "get"],
    "pocket_verb": ["drop", "press", "sink", "get"],
    "over_verb": ["lay", "spread", "settle"],
    "onto_verb": ["slide", "hang", "drop"],
    "tray": ["back in the tray", "into the tray on the left", "inside the bin", "into the parts tray"],
    "hole": ["into the hole meant for it", "into its matching hole in the fixture", "into the bore that fits it",
             "into the fixture", "into the hole of matching size", "into the hole with its diameter"],
    "pocket": ["into the hex-shaped pocket that fits it", "into its matching pocket in the fixture", "into the fixture",
               "into the hexagonal recess of its size", "into the pocket made for it"],
    "stand": ["in the tray with the threads pointing up", "in the tray, standing upright on its head"],
    "small": ["slimmer", "skinnier"], "large": ["fatter", "chunkier"], "middle": ["intermediate", "medium"],
    "near": ["that is nearest the tray", "lying closest to the tray"], "far": ["that is farthest from the tray"],
    "size": ["M{s}", "{s} mm"],
}
ING = {"put": "putting", "set": "setting", "drop": "dropping", "slot": "slotting", "plug": "plugging", "pop": "popping",
       "stand": "standing", "slip": "slipping", "transfer": "transferring"}


def ing(verb):
    if verb in ING:
        return ING[verb]
    return (verb[:-1] if verb.endswith("e") and not verb.endswith("ee") else verb) + "ing"


class Gen:
    def __init__(self, split, seed):
        self.k = {"tune": 0, "holdout": 1, "wild": 2}[split]
        self.r = random.Random(seed)

    def pick(self, key):
        if self.k == 2:
            return self.r.choice(V[key][0] + V[key][1] + WILD.get(key, []))
        return self.r.choice(V[key][self.k])

    def scene(self, kinds):
        """kinds: dict kind -> list of sizes (bolts as (d, l)); returns parts list."""
        parts, used = [], []
        def place():
            for _ in range(200):
                p = (round(self.r.uniform(0.45, 0.90), 3), round(self.r.uniform(-0.50, -0.18), 3))
                if all(abs(p[0] - q[0]) + abs(p[1] - q[1]) > 0.06 for q in used):
                    used.append(p)
                    return (p[0], p[1], -0.17)
            raise RuntimeError
        for kind, sizes in kinds.items():
            for s in sizes:
                if kind == "bolt":
                    parts.append(PartObservation(f"bolt_m{s[0]}x{s[1]}", "bolt", s[0], place(), s[1]))
                else:
                    parts.append(PartObservation(f"{kind}_m{s}", kind, s, place()))
        for kind, s in self.r.sample(CLUTTER, self.r.choice((0, 1, 2))):
            if not any(p.part_id == f"{kind}_m{s}" for p in parts):
                parts.append(PartObservation(f"{kind}_m{s}", kind, s, place()))
        return parts

    def ref(self, target, parts, allow_position=True):
        """A phrase naming `target` uniquely among the kit parts of its kind (public style)."""
        kind = target.kind
        kit = sorted([p for p in parts if p.kind == kind and (kind != "washer" or p.size_mm == 33)
                      and (kind != "nut" or p.size_mm in NUTS)], key=lambda p: p.size_mm)
        rank = kit.index(target) if target in kit else 0
        options = [("size", None)]
        if len(kit) == 1:
            options += [("kind", None)] * 3
        if len(kit) == 2:
            options += [("cmp", None)] * 3 + [("of2", None)]
        if len(kit) == 3:
            options += [("sup", None)] * 2 if rank in (0, 2) else [("mid", None)] * 2
        if len(kit) >= 2 and allow_position:
            d = sorted(((p.position[0] - TRAY[0]) ** 2 + (p.position[1] - TRAY[1]) ** 2) ** 0.5 for p in kit)
            if all(b - a > 0.03 for a, b in zip(d, d[1:])):
                dt = ((target.position[0] - TRAY[0]) ** 2 + (target.position[1] - TRAY[1]) ** 2) ** 0.5
                if dt in (d[0], d[-1]) and len(kit) == 2:
                    options += [("pos", "near" if dt == d[0] else "far")] * 2
        how, arg = self.r.choice(options)
        if how == "kind":
            return f"the {kind}", how
        if how == "size" and self.k == 2 and self.r.random() < 0.3:
            return self.r.choice([f"the {kind} M{target.size_mm}", f"the {kind} of size M{target.size_mm}"]), how
        if how == "cmp" and self.k == 2 and self.r.random() < 0.4:
            word = "smaller" if rank == 0 else "larger"
            return self.r.choice([f"the {kind} with the {word} diameter", f"the {kind} that is {word}",
                                  f"the {word} one of the two {kind}s"]), how
        if how == "size":
            s = self.pick("size").format(s=target.size_mm)
            if kind == "bolt" and self.r.random() < 0.3:
                s = f"M{target.size_mm}x{target.length_mm}"
            return f"the {s} {kind}", how
        if how == "cmp":
            if kind == "bolt" and self.r.random() < 0.4:
                return f"the {'shorter' if rank == 0 else 'longer'} bolt", how
            return f"the {self.pick('small' if rank == 0 else 'large')} {kind}", how
        if how == "of2":
            return f"the {'smaller' if rank == 0 else 'larger'} of the two {kind}s", how
        if how == "sup":
            if kind == "bolt" and self.r.random() < 0.4:
                return f"the {'shortest' if rank == 0 else 'longest'} bolt", how
            return f"the {self.pick('smallest' if rank == 0 else 'largest')} {kind}", how
        if how == "mid":
            if self.k == 2 and self.r.random() < 0.4:
                ext = ("longest", "shortest") if kind == "bolt" and self.r.random() < 0.5 else ("largest", "smallest")
                a, b = ext if self.r.random() < 0.5 else ext[::-1]
                return f"the {kind} that is neither the {a} nor the {b}", how
            return f"the {self.pick('middle')} {kind}", how
        if how == "pos":
            return f"the {kind} {self.pick(arg)}", how
        raise ValueError(how)

    # one placement: returns (imperative text, gerund text, passive text, expected step(s), features)
    def placement(self, parts, goal, target, washer=None, base=None):
        ref, how = self.ref(target, parts)
        if goal == "tray":
            verb, dest = self.pick("tray_verb"), self.pick("tray")
            step = [(target.part_id, "tray", "", "")]
            passive = f"{ref} is in the tray"
        elif goal == "stand":
            verb, dest = self.pick("stand_verb"), self.pick("stand")
            step = [(target.part_id, "tray", "", "standing")]
            passive = f"{ref} is standing on its head in the tray"
        elif goal == "hole":
            verb, dest = self.pick("hole_verb"), self.pick("hole")
            if self.r.random() < 0.2:
                dest = f"into the M{target.size_mm} hole"
            step = [(target.part_id, f"bore_m{target.size_mm}", "", "")]
            passive = f"{ref} is in its hole"
        elif goal == "pocket":
            verb, dest = self.pick("pocket_verb"), self.pick("pocket")
            if self.r.random() < 0.2:
                dest = f"in the M{target.size_mm} hex pocket"
            step = [(target.part_id, f"hex_m{target.size_mm}", "", "")]
            passive = f"{ref} is seated in its pocket"
        elif goal == "over":  # washer over a hole: base = the hole's size
            verb = self.pick("over_verb")
            bolts = sorted([p for p in parts if p.kind == "bolt"], key=lambda p: p.size_mm)
            hole = self.r.choice(["size", "ext"] + (["bolt"] if any(b.size_mm == base for b in bolts) else []))
            if hole == "size":
                where = f"the M{base} hole"
            elif hole == "ext":
                base = self.r.choice((16, 30))
                where = f"the {'smallest' if base == 16 else 'largest'} hole"
            else:
                bolt = next(b for b in bolts if b.size_mm == base)
                bref, _ = self.ref(bolt, parts, allow_position=False)
                where = f"the hole that matches {bref}"
            dest = self.r.choice(["over ", "flat over "] + ([] if verb.startswith("cent") else ["centered over "])) + where
            step = [(target.part_id, f"bore_m{base}", "", "")]
            passive = f"{ref} is lying over {where}"
        elif goal == "onto":  # washer around a standing bolt
            verb = self.pick("onto_verb")
            bref, _ = self.ref(base, parts, allow_position=False)
            bref = bref.replace("the ", "the standing ", 1) if self.r.random() < 0.6 else bref
            dest = self.r.choice(["onto ", "over ", "down over ", "around "]) + bref
            step = [(target.part_id, "", base.part_id, "")]
            passive = f"{ref} is on {bref}"
        elif goal == "through":
            verb = self.pick("hole_verb")
            dest = self.r.choice(["through it", "through the washer", "through it into that hole",
                                  "through the washer into the same hole"])
            step = [(target.part_id, f"bore_m{washer[1]}", washer[0], "")]
            passive = f"{ref} is through the washer"
        else:
            raise ValueError(goal)
        text = f"{verb} {ref} {dest}"
        if goal == "stand" and verb == "stand" and self.r.random() < 0.5:
            text = f"stand {ref} on its head in the tray"
        return {"imp": text, "ing": f"{ing(verb)} {ref} {dest}", "passive": passive, "steps": step,
                "how": how, "goal": goal, "ref": ref}

    def single(self):
        goal = self.r.choice(["tray", "tray", "stand", "hole", "hole", "pocket", "pocket", "over", "onto"])
        if goal in ("tray",):
            kind = self.r.choice(["bolt", "nut", "washer"])
        else:
            kind = {"stand": "bolt", "hole": "bolt", "pocket": "nut", "over": "washer", "onto": "washer"}[goal]
        kinds = {"bolt": self.r.sample(BOLTS, self.r.choice((1, 2, 2, 3))) if kind == "bolt" or goal in ("over", "onto") else [],
                 "nut": self.r.sample(NUTS, self.r.choice((1, 2, 2, 3))) if kind == "nut" else [],
                 "washer": [33] if kind == "washer" else []}
        if goal == "onto":
            kinds["bolt"] = self.r.sample(BOLTS, self.r.choice((1, 1, 2)))
        parts = self.scene(kinds)
        target = self.r.choice([p for p in parts if p.kind == kind and p.part_id in
                                {f"bolt_m{d}x{l}" for d, l in BOLTS} | {f"nut_m{s}" for s in NUTS} | {"washer_m33"}])
        base = None
        if goal == "over":
            base = self.r.choice([16, 24, 30])
        if goal == "onto":
            base = self.r.choice([p for p in parts if p.kind == "bolt"])
        pl = self.placement(parts, goal, target, base=base)
        text = pl["imp"][0].upper() + pl["imp"][1:] + "."
        if goal == "tray" and self.r.random() < 0.3:
            text = self.pick("pickup").format(ref=pl["ref"], verb=self.pick("tray_verb"), dest=self.pick("tray"))
        return text, parts, pl["steps"], f"1:{goal}:{pl['how']}", False

    def double(self):
        """Two placements on different parts (or washer then bolt through it)."""
        if self.r.random() < 0.2:  # washer over a hole, then a bolt through it
            d = self.r.choice(BOLTS)
            parts = self.scene({"bolt": [d] + self.r.sample([b for b in BOLTS if b != d], self.r.choice((0, 1))),
                                "washer": [33]})
            washer = next(p for p in parts if p.part_id == "washer_m33")
            bolt = next(p for p in parts if p.part_id == f"bolt_m{d[0]}x{d[1]}")
            a = self.placement(parts, "over", washer, base=d[0])
            hole = a["steps"][0][1]
            if hole != f"bore_m{d[0]}":  # "largest/smallest hole" picked another hole: insert the bolt of that size
                return self.double()
            b = self.placement(parts, "through", bolt, washer=(washer.part_id, d[0]))
            return self.join(a, b, parts, "2:through", force_order=True)
        goals = self.r.sample(["tray", "hole", "pocket", "over", "stand", "tray"], 2)
        kinds_for = {"hole": "bolt", "stand": "bolt", "pocket": "nut", "over": "washer"}
        ka = kinds_for.get(goals[0]) or self.r.choice(["bolt", "nut", "washer"])
        kb = kinds_for.get(goals[1]) or self.r.choice([k for k in ("bolt", "nut", "washer") if k != ka] or ["nut"])
        if ka == kb == "washer":
            kb = "nut"
            goals[1] = "tray" if goals[1] == "over" else goals[1]
        if kb == "nut" and goals[1] not in ("tray", "pocket"):
            goals[1] = "pocket"
        if kb == "washer" and goals[1] not in ("tray", "over"):
            goals[1] = "tray"
        if kb == "bolt" and goals[1] not in ("tray", "hole", "stand"):
            goals[1] = "hole"
        need = Counter([ka, kb])
        kinds = {}
        for kind in ("bolt", "nut", "washer"):
            pool = BOLTS if kind == "bolt" else NUTS if kind == "nut" else [33]
            n = need[kind]
            if kind == "washer":
                kinds[kind] = [33] if (n or goals[0] == "over" or goals[1] == "over") else []
                continue
            extra = self.r.choice((0, 1)) if n else 0
            if goals.count("over") and kind == "bolt" and not n:
                extra = self.r.choice((0, 1, 2))
            kinds[kind] = self.r.sample(pool, min(len(pool), n + extra))
        parts = self.scene(kinds)
        kit_ids = {f"bolt_m{d}x{l}" for d, l in BOLTS} | {f"nut_m{s}" for s in NUTS} | {"washer_m33"}
        ta = self.r.choice([p for p in parts if p.kind == ka and p.part_id in kit_ids])
        tb = self.r.choice([p for p in parts if p.kind == kb and p.part_id in kit_ids and p is not ta])
        a = self.placement(parts, goals[0], ta, base=self.r.choice([16, 24, 30]))
        b = self.placement(parts, goals[1], tb, base=self.r.choice([16, 24, 30]))
        if a["steps"][0][1] == b["steps"][0][1] and a["steps"][0][1] != "tray":
            return self.double()
        return self.join(a, b, parts, f"2:{goals[0]}+{goals[1]}")

    def join(self, a, b, parts, tag, force_order=False):
        cap = lambda s: s[0].upper() + s[1:]
        frames_t = [
            ("{A}, then {b}.", True), ("{A}, and then {b}.", True), ("{A}. Then {b}.", True),
            ("First {a}, then {b}.", True), ("{A} before {b_ing}.", True), ("{A} and {b}.", False),
            ("{A}, and {b}.", False), ("After {a_ing}, {b}.", True), ("{B} after {a_ing}.", True),
            ("Once {a_passive}, {b}.", True),
        ]
        frames_h = [
            ("{A}; after that, {b}.", True), ("{A}, followed by {b_ing}.", True), ("Start by {a_ing}, then {b}.", True),
            ("Before {b_ing}, {a}.", True), ("{B} once {a_passive}.", True), ("{A}. Next, {b}.", True),
            ("{A}, and afterwards {b}.", True), ("{B}, but first {a}.", True), ("{A}. Also {b}.", False),
            ("{A} and also {b}.", False), ("When {a_passive}, {b}.", True),
        ]
        frames_w = [
            ("{A}, as well as {b_ing}.", False), ("{A}. {B}.", False), ("{A}; {b}.", False),
            ("1) {a}. 2) {b}.", True), ("Please {a}, and then {b}.", True), ("Could you {a} and then {b}?", True),
            ("{A}, and also {b}.", False), ("Your task: {a}, then {b}.", True), ("{B}, after {a_ing}.", True),
            ("{A} first, and {b} afterwards.", True), ("Begin by {a_ing}; then {b}.", True),
        ]
        frames = frames_t if self.k == 0 else frames_h if self.k == 1 else frames_t + frames_h + frames_w
        if force_order:
            frames = [f for f in frames if f[1] and "{B}" not in f[0].split("{A}")[0]] or frames
        frame, ordered = self.r.choice(frames)
        text = frame.format(A=cap(a["imp"]), a=a["imp"], B=cap(b["imp"]), b=b["imp"], a_ing=a["ing"],
                            b_ing=b["ing"], a_passive=a["passive"])
        text = cap(text)
        return text, parts, a["steps"] + b["steps"], tag, ordered

    def exclusion(self):
        """One placement plus a part that must stay ("tell parts apart by size alone")."""
        kind = self.r.choice(["bolt", "nut"])
        pool = BOLTS if kind == "bolt" else NUTS
        sizes = self.r.sample(pool, 2)
        parts = self.scene({kind: sizes})
        kit = [p for p in parts if p.kind == kind and p.size_mm in {s[0] if kind == "bolt" else s for s in sizes}]
        target, other = self.r.sample(kit, 2)
        goal = "hole" if kind == "bolt" else "pocket"
        a = self.placement(parts, goal, target)
        oref = f"the M{other.size_mm} {kind}" if a["how"] != "size" else \
            f"the {'smaller' if other.size_mm < target.size_mm else 'larger'} {kind}"
        stays = ([f"Leave {oref} where it is.", f"Leave {oref} alone.", f"Do not move {oref}."] if self.k == 0 else
                 [f"Leave {oref} untouched.", f"Don't touch {oref}.", f"Keep {oref} where it is."])
        if self.k == 2:
            stays += [f"{oref[0].upper()}{oref[1:]} must stay where it is.", f"Leave {oref} out of it.",
                      f"Without touching {oref}, {a['imp']}."]
        choice = self.r.choice(stays)
        if choice.startswith("Without"):
            return choice, parts, a["steps"], f"1:{goal}+stay", False
        text = a["imp"][0].upper() + a["imp"][1:] + ". " + choice
        return text, parts, a["steps"], f"1:{goal}+stay", False

    def pair(self):
        """Two parts of one kind named by coordinated modifiers: "the smallest and the largest nuts"."""
        kind = self.r.choice(["bolt", "nut"])
        pool = BOLTS if kind == "bolt" else NUTS
        parts = self.scene({kind: list(pool)})
        kit = sorted([p for p in parts if p.kind == kind and p.size_mm in {s[0] if kind == "bolt" else s for s in pool}],
                     key=lambda p: p.size_mm)
        i, j = sorted(self.r.sample(range(3), 2))
        words = {0: ["smallest", "shortest" if kind == "bolt" else "smallest"], 1: ["medium", "middle-sized"],
                 2: ["largest", "longest" if kind == "bolt" else "biggest"]}
        mods = [self.r.choice(words[i] + [f"M{kit[i].size_mm}"]), self.r.choice(words[j] + [f"M{kit[j].size_mm}"])]
        if self.r.random() < 0.5:
            mods, (i, j) = mods[::-1], (j, i)
        goal = self.r.choice(["tray", "own"])
        dest = "in the tray" if goal == "tray" else (
            "into their matching holes" if kind == "bolt" else "in their hex pockets")
        verb = self.pick("tray_verb" if goal == "tray" else "hole_verb" if kind == "bolt" else "pocket_verb")
        the2 = self.r.choice(["the ", ""])
        text = f"{verb.capitalize()} the {mods[0]} and {the2}{mods[1]} {kind}s {dest}."
        seat = lambda p: "tray" if goal == "tray" else (f"bore_m{p.size_mm}" if kind == "bolt" else f"hex_m{p.size_mm}")
        return text, parts, [(kit[i].part_id, seat(kit[i]), "", ""), (kit[j].part_id, seat(kit[j]), "", "")], "2:pair", False

    def case(self):
        x = self.r.random()
        if self.k == 2 and x < 0.05:
            return self.pair()
        return self.single() if x < 0.45 else self.double() if x < 0.9 else self.exclusion()


def run(split, n, seed, show):
    g = Gen(split, seed)
    by_tag, fails = defaultdict(lambda: [0, 0]), []
    for _ in range(n):
        text, parts, want, tag, ordered = g.case()
        got = [(s.part_id, s.target_seat_id, s.on_part_id, s.pose) for s in parse_instruction(text, parts, SEATS)]
        ok = got == want if ordered else sorted(got) == sorted(want)
        by_tag[tag.split(":")[0] + ":" + tag.split(":")[1]][0] += ok
        by_tag[tag.split(":")[0] + ":" + tag.split(":")[1]][1] += 1
        if not ok:
            fails.append((tag, text, want, got))
    total = sum(v[0] for v in by_tag.values())
    print(f"[{split}] {total}/{n} = {100 * total / n:.1f}%")
    for tag, (ok, cnt) in sorted(by_tag.items()):
        print(f"   {tag:24s} {ok:4d}/{cnt:<4d}")
    for tag, text, want, got in fails[:show]:
        print(f"  FAIL {tag:22s} {text}\n       want {want}\n       got  {got}")
    return total, n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="tune", choices=("tune", "holdout", "wild", "both"))
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", type=int, default=30)
    args = ap.parse_args()
    for split in (("tune", "holdout") if args.split == "both" else (args.split,)):
        run(split, args.n, args.seed + {"tune": 0, "holdout": 1000, "wild": 2000}[split], args.show)
