"""Counterfactuals share exactly the same two operations but have different priority."""
import json
import random
import re
from itertools import permutations

from policy.order_text import prompts

TRAIN = [
    ("{a}, then {b}.", "{a}, but first {b}.", "{a} and {b} in any order."),
    ("{a} before you {b}.", "{a} after you {b}.", "{a} and {b}."),
    ("Begin with this: {a}. Finish with this: {b}.", "Finish with this: {a}. Begin with this: {b}.",
     "The two independent jobs: {a}; {b}."),
    ("{a}; {b}. The former goes first.", "{a}; {b}. The latter goes first.", "{a}; {b}. Either may go first."),
    ("{a}; {b}. Do the first job before the second.", "{a}; {b}. Do the second job before the first.",
     "{a}; {b}. Either sequence is fine."),
    ("{a}; {b}. Give the {x} priority.", "{a}; {b}. Give the {y} priority.", "{a}; {b}. Neither takes priority."),
    ("{a}; {b}. The {y} can wait until the {x} is done.", "{a}; {b}. The {x} can wait until the {y} is done.",
     "{a}; {b}. There is no priority between the two."),
    ("{a}; {b}. Do the jobs in sequence as written.", "{a}; {b}. Do the jobs in reverse sequence.",
     "{a}; {b}. The sequence does not matter."),
    ("{a}; {b}. Save the {y} for last.", "{a}; {b}. Save the {x} for last.",
     "{a}; {b}. You may choose the order."),
    ("{a}; {b}. The second depends on the first.", "{a}; {b}. The first depends on the second.",
     "{a}; {b}. Neither operation depends on the other."),
    ("Once you {a}, {b}.", "Before you {a}, {b}.", "Both are needed: {a}; {b}."),
    ("{a}; {b}. The {x} operation precedes the {y} operation.", "{a}; {b}. The {y} operation precedes the {x} operation.",
     "{a}; {b}. No precedence is required."),
    ("{a}; {b}. Let the former precede the latter.", "{a}; {b}. Let the latter precede the former.",
     "{a}; {b}. You need not put one ahead of the other."),
]
VALID = [
    ("{a}; {b}. The former comes earlier.", "{a}; {b}. The latter comes earlier.", "{a}; {b}. The order is immaterial."),
    ("Start by doing this: {a}. Finally, {b}.", "Do this last: {a}. To start, {b}.", "Your choice of sequence: {a}; {b}."),
    ("{a}; {b}. The {y} is lower priority.", "{a}; {b}. The {x} is lower priority.", "{a}; {b}. Neither has higher priority."),
    ("{a}; {b}. The second job must wait for the first.", "{a}; {b}. The first job must wait for the second.",
     "{a}; {b}. The two may be done independently."),
]


def records(demos, training):
    rng = random.Random(617 if training else 839)
    pool = {k: [] for k in ("bolt", "nut", "washer")}
    for t in demos:
        m = re.fullmatch(r"(?:move|seat|place|center) the m(\d+) (bolt|nut|washer) (?:over|in|on) the (?:m(\d+) )?(?:hex )?(tray|pocket|hole)\.", t.lower())
        if m and (not m[3] or m[2] == "washer" or m[1] == m[3]):
            pool[m[2]].append(t.lower().rstrip("."))
    for k, d in (("bolt","its matching hole"),("nut","its matching pocket"),("washer","the M24 hole")):
        for action in ("move", "place", "set", "put", "lower", "position"):
            pool[k].extend([f"{action} the {k} in the tray", f"{action} the {k} {'over' if k=='washer' else 'in'} {d}"])
    rows = {}
    for x, y in permutations(pool, 2):
        for triple in (TRAIN if training else VALID):
            for _ in range(24 if training else 10):
                a, b = rng.choice(pool[x]), rng.choice(pool[y])
                for label, template in enumerate(triple):
                    src = template.format(a=a,b=b,x=x,y=y)
                    p,q = prompts(src,x,y)
                    if p in rows and rows[p] != (q,label):
                        raise ValueError("ambiguous training label")
                    rows[p] = (q,label)
    return [(p,q,l) for p,(q,l) in sorted(rows.items())]


def hard_pairs(demos):
    """Use matched comparison and reference substitutions instead of repeating whole templates."""
    pool = {k:[t.lower().strip(".") for t in demos if f" {k} " in t.lower()
               and not any(w in t.lower() for w in (" and ", " then ", "bolt nearer"," upright "," shank "))]
            for k in ("nut","washer","bolt")}
    rng=random.Random(62338)
    rows={}
    for _ in range(5300):
        x,y=rng.sample(sorted(pool),2)
        a,b=rng.choice(pool[x]),rng.choice(pool[y])
        dest=lambda t: next((d for d in ("tray","hole","pocket") if d in t.split()),None)
        dx,dy=dest(a),dest(b)
        refs=[(f"the {x} operation",f"the {y} operation"),("job one","job two"),
              ("the former","the latter"),("the first placement","the second placement"),
              ("the former move","the latter move"),(f"moving the {x}",f"moving the {y}")]
        if dx and dy and dx!=dy:
            refs.append((f"the {dx} placement",f"the {dy} placement"))
        r,s=rng.choice(refs)
        header=f"{a}{rng.choice(('; ','. ', ', and '))}{b}. "
        earlier=["must precede","has priority over","comes ahead of","should be finished earlier than","needs to happen before",
                 "makes it possible to start","must already be finished before starting"]
        later=["must follow","depends on","should be finished later than","has lower priority than","cannot begin until you finish",
               "is postponed until after","must wait until the completion of"]
        for verb,z in ((rng.choice(earlier),0),(rng.choice(later),1)):
            for u,v,label in ((r,s,z),(s,r,1-z)):
                src=header+f"{u} {verb} {v}."
                p,q=prompts(src,x,y)
                rows[p]=(q,label)
        for cue,label in rng.choice((
            [(f"make {r} a priority.",0),(f"make {s} a priority.",1),("both share the same priority.",2)],
            [(f"{s} comes at the very end.",0),(f"{r} comes at the very end.",1),("both jobs can be done in either sequence.",2)],
            [(f"deal with {r} straight away.",0),(f"deal with {s} straight away.",1),("there is no restriction on sequence.",2)],
            [("use the stated sequence.",0),("invert the listed sequence.",1),("pick whichever sequence is easier.",2)])):
            p,q=prompts(header+cue,x,y);rows[p]=(q,label)
    return [(p,q,l) for p,(q,l) in sorted(rows.items())]
