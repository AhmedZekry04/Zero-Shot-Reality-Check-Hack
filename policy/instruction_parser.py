"""Turn language and perceived current/goal landmarks into an ordered manipulation plan."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import dist
import os
import re

Point = tuple[float, float, float]
MIN_GOAL_MOTION_M = 0.02

_STEMS = ("pick up", "put", "place", "drop", "move", "set", "carry", "insert", "seat", "lay", "slide", "center",
          "centre", "stand", "leave", "fit", "push", "lower", "return", "transfer", "bring", "take", "position", "get",
          "thread", "stack", "mount", "sit", "plug", "load", "grab", "lift", "nest", "deposit", "store", "press", "rest",
          "align", "slot", "guide", "stick", "settle", "relocate", "stow", "pop", "slip", "install", "locate", "feed",
          "pass", "hang", "tuck", "shift", "keep", "screw", "arrange", "orient", "sink", "tidy", "clear", "lodge")


STAY_OTHER = __import__("os").environ.get("ZS_STAY_OTHER", "1") == "1"


def _inflect(stem):
    """put -> put|puts|putting|..., pick up -> pick(s|ed|ing) up."""
    head, *rest = stem.split()
    forms = {head, head + "s", head + "es", head + "ed", head + "d", head + "ing"}
    if head.endswith("e"):
        forms.add(head[:-1] + "ing")
    if head.endswith("y"):
        forms |= {head[:-1] + "ies", head[:-1] + "ied"}
    if re.fullmatch(r"(?:.*[^aeiou])?[aeiou][bdgklmnprt]", head):  # drop -> dropping, set -> setting
        forms |= {head + head[-1] + "ing", head + head[-1] + "ed"}
    return "(?:" + "|".join(sorted(forms, key=len, reverse=True)) + ")" + "".join(r"\s+" + w for w in rest)


_VERB = "(?:" + "|".join(_inflect(s) for s in sorted(set(_STEMS), key=len, reverse=True)) + ")"
_DET = r"(?:the|a|an|both|each|all|its|their|it|them|one|this|that|every|either|any)"
# "and" starts a new placement when a determiner (optionally after one verb word) follows: "... and the nut ...",
# "... and seat the nut ..." -- not "pick up the bolt and place it", not "flat and centered over".
_CLAUSE_BREAK = re.compile(
    r"\bthen\b|\bbefore\b|\bfollowed by\b|\bafter (?:that|this|which)\b|\bafterwards\b|\bnext\b(?!\s+to\b)"
    r"|\bsubsequently\b|\bas well as\b|\band(?=\s+(?:also\s+)?(?:[a-z'-]+\s+)?(?:the|a|an|both|each|all|its|their)\b)"
    r"|,(?=\s*(?:the\s+)?(?:m\d+\s+)?(?:bolt|nut|washer|screw|ring)s?\b)"
    r"|,(?=\s*(?:and\s+)?(?:second(?:ly)?|third(?:ly)?|finally|lastly)\b)"
    # "Seat the nut in its pocket, put the smaller bolt into the M16 hole, then ...": a comma before a placement verb
    # and its noun phrase starts a clause (else the middle step of a three-part list is swallowed by the first)
    + (rf"|,(?=\s*{_VERB}\s+(?:the|a|an|both|each|its|their)\b)" if os.environ.get("ZS_COMMA_VERB", "1") == "1" else "")
)
# descriptive names for a part when no kind noun is used (applied to the noun phrase only)
_DESCRIPTORS = (
    (re.compile(r"\b(?:hex(?:agon(?:al)?)?|six[\s-]sided)(?:[\s-]+(?:shaped\s+)?(?:pieces?|parts?|items?|fasteners?"
                r"|things?|objects?|components?|ones?))?\b|\b(?:pieces?|parts?|items?|fasteners?|things?)\s+with\s+six\s+sides"
                r"\b|\bhexagons\b"), "nut"),
    (re.compile(r"\b(?:dis[ck]s?|(?:donut|doughnut|ring)[\s-]shaped(?:\s+(?:pieces?|parts?|items?|things?))?"
                r"|(?:round[\s,]+flat|flat[\s,]+round|annular)(?:\s+(?:pieces?|parts?|items?|things?|ones?))?)\b"), "washer"),
    (re.compile(r"\b(?:threaded\s+(?:rods?|parts?|pieces?|fasteners?|items?)|rods?|studs?"
                r"|long\s+(?:fasteners?|parts?|pieces?))\b"), "bolt"),
)
_GENERIC = re.compile(r"\b(?:fasteners?|parts?|pieces?|items?|components?|objects?|things?)\b")
# a modifier after the noun that still picks the part: "with the larger diameter", "that is smaller", "of size M24"
_POST = (r"^\s*,?\s*(?:(?:with|having)\s+(?:the\s+|a\s+)?(?:[\w-]+\s+){1,2}?(?:diameter|size|length|thread|shank|width"
         r"|across[\s-]flats)\b(?!-)|(?:that|which)\s+(?:is|are|looks?)\s+(?:not\s+)?(?:the\s+)?[\w-]+(?:\s+one)?(?:\s+of\s+the\s+\w+)?\b"
         r"|of\s+(?:size\s+)?m?\s*\d+(?:\s*mm)?\b|m\s*\d+(?:\s*x\s*\d+)?\b)")
_NP_END = re.compile(r"\b(?:into|in|onto|on|to|over|inside|through|down|around|across|above|from|and)\b")
_EXT = r"(?:larg|bigg|small|tini|long|short|wid|narrow|thinn|thick|heavi|light)est"
# "neither the largest nor the smallest" / "not the smallest or the largest": the middle one
_NEITHER = re.compile(rf"\b(?:neither|not)\s+(?:the\s+)?({_EXT})\s+(?:nor|or|and\s+not)\s+(?:the\s+)?({_EXT})\b")
_NOT_EXT = re.compile(rf"\bnot\s+(?:the\s+)?({_EXT})\b")
# "the smallest and the largest nuts" / "the M24 and the M36 nut": one noun phrase per part
_COORD = re.compile(r"\b(?:both\s+)?(?:the\s+)?(m\d+(?:x\d+)?|[a-z]+(?:[\s-]sized)?)\s+and\s+(?:the\s+)?"
                    r"(m\d+(?:x\d+)?|[a-z]+(?:[\s-]sized)?)\s+(bolt|nut|washer|screw)s?\b")
_SENTENCE = re.compile(r"[.;!?]+(?=\s|$)|[.;!?]+(?=[a-z])")
# "After X, Y" / "Once X, Y" / "Before Y, X" and "Y after X" / "Y once X" / "Y, but first X": execution order
_LEAD_SUB = re.compile(r"^(after|once|when|whenever|as soon as|before)\s+(.+?)\s*,\s*(.+)$")
_TRAIL_SUB = re.compile(r"^(.+?)\s*,?\s+(?:but\s+)?(?:only\s+)?(after|once|when|as soon as)\s+(?!that\b|this\b|which\b)(.+)$")
_BUT_FIRST = re.compile(r"^(.+?)\s*,?\s+but\s+(?:do\s+)?first\s*,?\s*(.+)$")
_FILLER = re.compile(
    r"^(?:please|kindly|now|ok(?:ay)?|robot|so|and|also|next|finally|lastly|then|first(?:ly)?|second(?:ly)?|third(?:ly)?"
    r"|after that|afterwards|subsequently|to (?:start|begin)(?: with)?|start(?:ing)? by|begin(?:ning)? by|step \d+"
    r"|would you mind|(?:could|can|would|will) you(?: please)?|i(?:'d| would) like(?: you to)?|i (?:want|need)(?: you to)?"
    r"|you (?:should|must|need to|have to|can|will)|we (?:need|want|have) to|let's|let us|go ahead and"
    r"|make sure(?: that)?(?: you)?(?: to)?|ensure(?: that)?|see (?:to it )?that|carefully|gently|slowly|just|simply"
    r"|your (?:task|job)(?: is)?(?: to)?"
    r"|task|goal|instruction|\d+[.):])(?=\W|$)[\s,:]*")
_SIZE = re.compile(r"\bm\s*(\d+)(?:\s*[x×]\s*(\d+))?(?:\s*mm)?\b")
_MM = re.compile(r"\b(\d+)\s*(?:mm|millimet(?:er|re)s?)\b(\s*long)?|\bsize\s+(\d+)\b")
BOLT_SIZE_BY_LENGTH = {50: 16, 70: 24, 100: 30}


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
_SMALL = re.compile(r"\b(?:small(?:er|est)?|little|tin(?:y|ier|iest)|narrow(?:er|est)?|thin(?:ner|nest)?|light(?:er|est)"
                    r"|skinn(?:y|ier|iest)|slim(?:mer|mest)?|mini|lesser)\b")
_LARGE = re.compile(r"\b(?:larg(?:e|er|est)|big(?:ger|gest)?|wid(?:e|er|est)|thick(?:er|est)?|heav(?:y|ier|iest)"
                    r"|fat(?:ter|test)?|chunk(?:y|ier|iest)|heft(?:y|ier|iest)|huge|giant|beef(?:y|ier|iest)"
                    r"|bulk(?:y|ier|iest)|great(?:er|est))\b")
_SHORT = re.compile(r"\b(?:short(?:er|est)?|stubb(?:y|ier|iest))\b")
_LONG = re.compile(r"\b(?:long(?:er|est)?|tall(?:er|est)?|lengthi(?:er|est))\b")
_MID = re.compile(r"\b(?:medium|middle|mid|intermediate|in-between|second[\s-](?:larg|bigg|small|long|short)est)"
                  r"(?:[\s-](?:sized?|length|one))?\b")
_LANDMARK = r"(?:the\s+)?(tray|bin|fixture|holes|pockets|robot|base|arm)\b"
_NEAR_TRAY = re.compile(rf"\b(?:near(?:er|est)?|clos(?:e|er|est)|next)\s+(?:to\s+)?{_LANDMARK}")
_FAR_TRAY = re.compile(rf"\b(?:far(?:ther|thest)?|fur(?:ther|thest)|away)\s+(?:away\s+)?(?:from\s+)?{_LANDMARK}")
_TRAY = re.compile(r"\b(?:tray|bin|box|container|basket)\b")
_AWAY = re.compile(r"\b(?:away|aside)\b")
_FIXTURE = re.compile(r"\bfixture\b")
_POCKET = re.compile(r"\b(?:pockets?|recess(?:es)?|sockets?|slots?|hex(?:agonal)? (?:holes?|cavit(?:y|ies)))\b")
_HOLE = re.compile(r"\b(?:holes?|bores?|openings?)\b")
_STANDING = re.compile(r"\b(?:standing|stand(?:s)?\s+up|upright|on (?:its|the) head|head[\s-]?down|vertical(?:ly)?|erect"
                       r"|(?:shank|threads?|tip)[\s-](?:pointing[\s-])?up(?:wards?)?)\b")
_OWN = re.compile(r"\bmatch\w*\b|\b(?:its|their) (?:own )?\b|\bown\b|\bcorrect\b|\bright\b|\bfits?\b")
_LEAVE = re.compile(r"\b(?:out|untouched|alone|where (?:it|they) (?:is|are|lies?|sits?)|in place|as (?:it|they) (?:is|are)"
                    r"|undisturbed|be)\b")
_NO_MOVE = re.compile(r"\b(?:do not|don't|dont|never|without)\s+(?:\w+\s+)?(?:mov|touch|disturb|us|handl)\w*\b")
_NEGATED = re.compile(r"^(?:do not|don't|dont|never|you (?:should|must) not)\s+(?:move|touch|disturb|use|handle|pick up)\b")
_STAYS = re.compile(r"\b(?:stays?|remains?|(?:must|should|is) not (?:to )?(?:be )?mov\w*|untouched)\b")
_DEST = re.compile(r"\b(?:tray|bin|box|holes?|bores?|openings?|pockets?|recess|sockets?|onto|through|on its head|upright|"
                   r"standing|over|around|away|fixture)\b")
_THROUGH = re.compile(r"\bthrough\s+(?:it|(?:the\s+)?(?:m\d+\s+)?(?:washer|ring|spacer)|its\s+(?:centre|center|hole|middle))\b")
_THAT_SEAT = re.compile(r"\b(?:that|the same)\s+(?:hole|bore|pocket|tray)\b")
_SUPPORT_WORDS = re.compile(r"\b(?:down|around|onto|on|over|on to)\b")


def _kind(word):
    word = word.rstrip("s")
    return {"screw": "bolt", "ring": "washer", "spacer": "washer"}.get(word, word)


def _strip(clause):
    clause = re.sub(r"\s+", " ", clause).strip(" ,:")
    while True:
        stripped = _FILLER.sub("", clause, count=1).strip(" ,:")
        if stripped == clause:
            return clause
        clause = stripped


def _direction(word):
    """Which part a modifier picks: a size, the middle, or the low/high end (None: not a size modifier)."""
    size = re.fullmatch(r"m(\d+)(?:x\d+)?", word)
    if size:
        return int(size[1])
    if _MID.fullmatch(word):
        return "mid"
    if _SMALL.fullmatch(word) or _SHORT.fullmatch(word):
        return "low"
    if _LARGE.fullmatch(word) or _LONG.fullmatch(word):
        return "high"
    return None


def _split_coordination(text):
    """"the smallest and the largest nuts" -> "the smallest nut and the largest nut" when the two modifiers pick
    different parts; "the larger and heavier nut" (both the high end) stays one part."""
    def one(match):
        first, second = _direction(match[1]), _direction(match[2])
        if first is None or second is None or first == second:
            return match[0]
        return f"the {match[1]} {match[3]} and the {match[2]} {match[3]}"
    return _COORD.sub(one, text)


def _ordered_pieces(sentence):
    """A sentence's placement clauses in execution order (subordinate "after/once/before" clauses moved)."""
    sentence = _strip(sentence)
    front = re.match(r"^((?:in|into|inside|to)\s+(?:the|its|their)\s+[^,]*?\b(?:tray|bin|hole|pocket|bore|recess|socket)s?)"
                     r"\s*,\s*(.+)$", sentence)
    if front:  # "In the tray, place the nut."
        sentence = f"{front[2]} {front[1]}"
    which = re.match(r"^(?:whichever|the)\s+(.+?)\s+(?:is|lies|sits)\s+(.+?)\s*,\s*([a-z]+)\s+(?:it|that one)\b(.*)$", sentence)
    if which:  # "Whichever bolt is farthest from the tray, insert it into its hole."
        sentence = f"{which[3]} the {which[1]} that is {which[2]}{which[4]}"
    inverted = re.match(r"^((?:in|into|inside|to)\s+.+?)\s+(?:goes|go|belongs|should go|must go)\s+(.+)$", sentence)
    if inverted:  # "Into its matching hole goes the smaller bolt."
        sentence = f"{inverted[2]} {inverted[1]}"
    without = re.match(r"^without\s+(?:\w+ing)\s+(.+?)\s*,\s*(.+)$", sentence)
    if without:  # "Without touching the M24 nut, seat the smaller nut ..."
        return _ordered_pieces(without[2]) + [f"leave {without[1]} alone"]
    lead = _LEAD_SUB.match(sentence)
    if lead:
        # the main clause starts at the first comma followed by a verb ("After standing X upright, head down, put Y")
        word, rest = lead[1], sentence[len(lead[1]):]
        cuts = [m.start() for m in re.finditer(",", rest)]
        cut = next((c for c in cuts if re.match(rf"^\s*,\s*(?:{_VERB}|[a-z]+\s+(?:the|a|an|both|each|its)\b)",
                                                 rest[c:]) and not re.match(r"^\s*,\s*(?:head|on|with|and|(?!(?:bring|feed)\b)(?:\w+ing|\w+ed))\b",
                                                                            rest[c:])), cuts[0])
        sub, main = _ordered_pieces(rest[:cut]), _ordered_pieces(rest[cut + 1:])
        return main + sub if word == "before" else sub + main
    first = _BUT_FIRST.match(sentence)
    if first:
        return _ordered_pieces(first[2]) + _ordered_pieces(first[1])
    trail = _TRAIL_SUB.match(sentence)
    if trail:
        return _ordered_pieces(trail[3]) + _ordered_pieces(trail[1])
    return [_strip(piece) for piece in _CLAUSE_BREAK.split(sentence)]


def _named(clause):
    """Replace a descriptive name ("the hex piece", "the round flat part", "the fastener") by the kind noun the
    rest of the parser understands, when the noun phrase has no kind noun of its own."""
    end = _NP_END.search(clause, 1)
    phrase = clause[:end.start()] if end else clause
    if _KIND.search(phrase):
        return clause
    for pattern, kind in _DESCRIPTORS:
        match = pattern.search(phrase)
        if match:
            noun = kind + ("s" if re.search(r"[^s]s$", match[0]) else "")
            return clause[:match.start()] + noun + clause[match.end():]
    match = _GENERIC.search(phrase)
    if not match:
        return clause
    rest = clause[match.end():]
    if _POCKET.search(rest) or re.search(r"\bhex\b", rest):
        kind = "nut"
    elif re.search(r"\b(?:onto|around|over|down)\b.*\b(?:bolt|screw)s?\b", rest) or re.search(
            r"^\s*(?:\w+\s+)?(?:flat\s+|centered\s+|centred\s+)?(?:over|across)\b.*\b(?:hole|bore)", rest):
        kind = "washer"
    elif _HOLE.search(rest):
        kind = "bolt"
    else:
        return clause
    noun = kind + ("s" if match[0].endswith("s") else "")
    return clause[:match.start()] + noun + clause[match.end():]


def _clauses(instruction):
    """(verb, subject, context, kind, plural, stay) per clause in execution order; `kind` is None for a pronoun
    subject; `stay` marks a part that must not be moved ("leave the M16 bolt alone", "do not touch the nut")."""
    active = False
    text = instruction.lower().replace("×", "x").replace("’", "'")
    text = re.sub(r"\bteh\b", "the", re.sub(r"\bpl[sz]\b", "please", re.sub(r"\bit's(?=\s+(?:own|matching|head|hole|pocket)\b)",
                                                                           "its", text)))
    text = re.sub(r"\s*(?:->|→|=>)\s*", " to ", text)
    text = re.sub(r"\b((?:bolt|nut|washer|screw|ring)s?)\s*:\s*", r"\1 to ", text)  # "Washer: tray."
    text = _NEITHER.sub(lambda m: "middle-sized" if {_direction(m[1]), _direction(m[2])} == {"low", "high"} else m[0], text)
    text = _split_coordination(text)
    text = text.replace(",", " , ")
    pieces = [_named(_strip(piece)) for sentence in _SENTENCE.split(text) for piece in _ordered_pieces(sentence)]
    for index, clause in enumerate(pieces):
        clause = re.sub(r"^((?:m\d+(?:x\d+)?\s+)?(?:bolt|nut|washer|screw|ring|spacer)s?)\b", r"the \1", clause)
        following = pieces[index + 1] if index + 1 < len(pieces) else ""
        tail = following[_KIND.search(following).end():] if _KIND.search(following) else ""
        stay = False
        negated = _NEGATED.match(clause)
        if negated:
            stay, clause = True, clause[negated.end():].strip()
        clause = re.sub(r"^(?:you|we)\s+(?:should\s+|must\s+|can\s+|will\s+|need to\s+|have to\s+)?", "", clause)
        verb = re.match(rf"^({_VERB})\b", clause)
        if not verb and not re.match(rf"^{_DET}\b", clause):
            # an unknown verb: one word followed by the noun phrase ("align the washer", "pressing the nut")
            verb = re.match(rf"^([a-z]+(?:-[a-z]+)?)(?=\s+(?:{_DET}|m\d+)\b)", clause)
            if verb and verb[1] in ("in", "into", "on", "onto", "to", "over", "inside", "with", "from", "of", "by",
                                    "at", "or", "but", "is", "are", "be", "was", "for", "near", "and", "under"):
                verb = None
        descriptive = not verb and re.search(r"^[^,]*?\b(?:is|are|was|were|seems?|looks?)\b(?!.*\b(?:in|into|on|onto|over)\b)",
                                             clause) and not _DEST.search(clause)
        if verb:
            active = True
            clause = clause[verb.end():].strip()
        elif descriptive or not re.match(r"^(?:the|a|an|both|each|all|its|their|it|one|other)\b", clause) or not (
                active or _DEST.search(clause) or _STAYS.search(clause) or _DEST.search(tail)):
            # not a placement ("The bolts are lying on the table."): remember the kind it names for "the larger one"
            named = _KIND.search(clause)
            if named:
                yield "", "", "", _kind(named[1]), False, "mention"
            continue
        verb_word = verb[1] if verb else ""
        if verb_word.startswith(("leav", "left", "keep", "kept")) and (_LEAVE.search(clause) or _STAYS.search(clause)):
            stay = True
        if verb_word.startswith(("ignor", "disregard", "skip")):
            stay = True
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
        size_after = re.match(r"^\s*(?:m\s*\d+(?:\s*x\s*\d+)?|\d+\s*mm)\b", context)  # "nut M24", "the bolt M16x50"
        if size_after:
            subject, context = subject + size_after[0], context[size_after.end():]
        if re.search(r"\b(?:away|aside)\b", subject) or re.match(r"^(?:stow|stor|stash|tid|clear)", verb_word):
            context += " away"  # "put away the nut", "stow the washer": the tray unless a seat is named
        if not context.strip(" ,") or context.strip(" ,") in ("both", "too", "as well", "also"):
            if not stay and _DEST.search(tail):  # "put the nut and the washer in the tray"
                context = " " + tail.strip()
        # post-noun modifiers count as part of the noun phrase: "the nut with the largest across-flats"
        post = re.match(_POST, context)
        described = subject + (post[0] if post else "")
        if post and not re.search(r"\b(?:near\w*|clos\w*|far\w*|fur\w*|next|away)\b", post[0]):
            context = context[post.end():]  # "the bolt with the larger diameter into its hole": not "the larger hole"
        selective = (_SMALL, _LARGE, _SHORT, _LONG, _MID, _NEAR_TRAY, _FAR_TRAY)
        collective = re.match(r"^(?:each|both|all|every)\b", subject.strip())
        plural = (bool(_PLURAL.search(subject))
                  and (collective or not re.search(r"\b(?:it|one|other)\b|\bof the\b", subject))
                  and not any(r.search(described) or r.search(context[:24]) for r in selective))
        subject = described
        if not verb and _STAYS.search(context) or _NO_MOVE.search(subject):
            stay = True
        yield verb_word, subject, context, kind, plural, stay


def _sizes(text, kind):
    """(diameter, length) cues written in `text`: "M24", "M24x70", "24 mm", "size 24", "a 50 mm long bolt"."""
    cues = [(int(m[1]), int(m[2]) if m[2] else None) for m in _SIZE.finditer(text)]
    for m in _MM.finditer(text):
        n = int(m[1] or m[3])
        if any(n in cue for cue in cues):
            continue
        if kind == "bolt" and m[1] and (m[2] or n in BOLT_SIZE_BY_LENGTH):
            cues.append((BOLT_SIZE_BY_LENGTH.get(n), n))
        else:
            cues.append((n, None))
    return cues


def _landmark(match, tray, seats):
    """Planar position of the landmark a near/far phrase names."""
    name = match[1]
    if name in ("tray", "bin"):
        return tray.position[:2] if tray is not None else None
    if name in ("robot", "base", "arm"):
        return (0.0, 0.0)
    fixed = [s.position[:2] for s in seats if s.kind != "tray"
             and (name == "fixture" or (s.kind == "hex_pocket") == (name == "pockets"))]
    return tuple(sum(c) / len(fixed) for c in zip(*fixed)) if fixed else None


def _referents(subject, context, kind, parts, tray, seats=()):
    """Parts the noun phrase can mean, narrowed by size words and position; clutter only if nothing else."""
    pool = [p for p in parts if p.kind == kind]
    cues = _sizes(subject, kind)
    if cues:
        exact = [p for p in pool if any((d is None or p.size_mm == d) and (n is None or p.length_mm == n)
                                        for d, n in cues)]
        kit_cues = [d for d, _ in cues if d in KIT_SIZES.get(kind, ())]
        if exact or not kit_cues:
            return exact
        # a kit size the task must contain but none read that size (sizing can slip a step): the closest one
        return _best(pool, lambda p: min(abs(p.size_mm - d) for d in kit_cues)) if pool else []
    kit = [p for p in pool if p.size_mm in KIT_SIZES.get(kind, ())]
    pool = kit or pool
    excluded = _NOT_EXT.search(subject)
    if excluded and len({p.size_mm for p in pool}) > 1:  # "the nut that is not the largest"
        extreme = _best(pool, lambda p: p.size_mm, largest=_direction(excluded[1]) == "high")
        pool = [p for p in pool if p not in extreme]
        subject = subject[:excluded.start()] + subject[excluded.end():]
    position = _NEAR_TRAY.search(context) or _FAR_TRAY.search(context)
    if position and not re.search(r"\b(?:into|in|onto|to|over|inside|through|on|for)\b", context[:position.start()]):
        where = _landmark(position, tray, seats or ([tray] if tray is not None else []))
        if where is not None:
            return _best(pool, lambda p: dist(p.position[:2], where), largest=bool(_FAR_TRAY.match(position[0])))
    mid = _MID.search(subject)
    if mid:
        sizes = sorted({p.size_mm for p in pool})
        word = mid[0]
        index = -2 if re.search(r"larg|bigg|long", word) else 1 if re.search(r"small|short", word) else (
            1 if len(sizes) >= 3 else None)
        if index is not None and len(sizes) >= 2:
            return [p for p in pool if p.size_mm == sizes[index]]
        return pool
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
    context = _NEAR_TRAY.sub("", _FAR_TRAY.sub("", context))
    # a destination that is ruled out does not count: "in its pocket, not in the tray"
    context = re.sub(r",?\s*(?:but\s+|and\s+)?(?:not|never)\s+(?:in|into|inside|on|onto|to|over)\b[^,]*", "", context)
    if _TRAY.search(context):
        return tray, True
    kind = "hex_pocket" if _POCKET.search(context) else "hole_vertical" if _HOLE.search(context) else None
    if kind is None and _FIXTURE.search(context) and part.kind in ("bolt", "nut"):
        return _own_seat(part, _natural_kind(part), seats), True  # "insert the bolt into the fixture"
    if kind is None:
        if _AWAY.search(context):  # "put the nut away"
            return tray, True
        return None, False
    candidates = [s for s in seats if s.kind == kind]
    seat_word = (_POCKET if kind == "hex_pocket" else _HOLE).search(context)
    # a size on the seat itself ("the M24 hole", "the hole for the M24 bolt"), not a later aside ("leaving the M16 ...")
    attached = re.split(r",|\b(?:leaving|without|but|and|then|except)\b", context[seat_word.end():])[0][:30]
    size = [d for d, _ in _sizes(context[:seat_word.end()], None) if d] or [
        d for d, _ in _sizes(attached, None) if d and part.kind != "washer"]
    if size:
        fits = [s for s in candidates if s.size_mm == size[0]]
        return (fits[0] if len(fits) == 1 else None), True
    before_seat = context[:seat_word.start()]
    preps = list(re.finditer(r"\b(?:into|in|over|onto|to|inside|above|across|on)\b", before_seat))
    if preps:  # only the seat's own noun phrase: "into the largest hole"
        before_seat = before_seat[preps[-1].end():]
    sized = [s for s in candidates if s.size_mm is not None]
    if _MID.search(before_seat) and len({s.size_mm for s in sized}) >= 3:
        middle = sorted({s.size_mm for s in sized})[1]
        fits = [s for s in sized if s.size_mm == middle]
        return (fits[0] if len(fits) == 1 else None), True
    if _SMALL.search(before_seat) or _LARGE.search(before_seat):
        best = _best(sized, lambda s: s.size_mm, largest=bool(_LARGE.search(before_seat)))
        return (best[0] if len(best) == 1 else None), True
    after = context[seat_word.end():]
    other = _KIND.search(after)
    if part.kind == "washer" and other and _kind(other[1]) == "bolt":  # "the hole that matches the larger bolt"
        post = re.match(_POST, after[other.end():])
        bolts = _referents(after[:other.end()] + (post[0] if post else ""), after[other.end():], "bolt", parts, tray,
                           seats)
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
    for verb, subject, context, kind, _, stay in clauses:
        # "leave the other bolt where it is": "other" is relative to the part being moved, which isn't resolved yet, so
        # it would reserve every bolt; such a part stays put anyway (only the named moves are planned)
        if stay is True and kind and not (STAY_OTHER and re.search(r"\b(?:other|others|remaining|rest)\b", subject)):
            used.update(p.part_id for p in _referents(subject, context, kind, current, tray, seats))
    steps: list[PlanStep] = []
    previous = None  # (kind, seat kind or "tray", own?) of the last resolved clause
    mentioned = None  # kind named by the last clause, placed or not ("leave the shorter bolt, move the longer one")
    last_context = ""
    for verb, subject, context, kind, plural, stay in clauses:
        mentioned, last_mentioned = kind or mentioned, mentioned
        earlier_context, last_context = last_context, context
        if stay:
            continue
        anaphor = re.match(r"^\s*(?:that|this|the same)\s+(?:m\d+\s+)?(bolt|nut|washer|screw)\b", subject)
        if anaphor and kind:  # "... over the hole that matches the smaller bolt, then insert that bolt ..."
            named = [m for m in _KIND.finditer(earlier_context) if _kind(m[1]) == kind]
            if named:
                start = max(earlier_context.rfind(" the ", 0, named[-1].start()), 0)
                subject = earlier_context[start:named[-1].end()]
        if kind is None:  # "it", "the smaller one", "the other"
            if not steps:
                if last_mentioned is None or re.match(r"^it\b", subject.strip()):
                    continue
                kind = last_mentioned
            else:
                kind = next(p.kind for p in current if p.part_id == steps[-1].part_id) if any(
                    p.part_id == steps[-1].part_id for p in current) else None
            if kind is None:
                continue
            if re.match(r"^it\b", subject.strip()) and not _SMALL.search(subject) and not _LARGE.search(subject):
                continue  # "pick up the X and place it ..." is folded into the clause that names X
        candidates = [p for p in _referents(subject, context, kind, current, tray, seats) if p.part_id not in used]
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
        if plural and len(candidates) > 1:  # "insert both bolts ..., the larger one first"
            hint = re.search(r"\b(\w+)(?:\s+one)?\s+first\b", context)
            if hint and (_LARGE.match(hint[1]) or _LONG.match(hint[1]) or _SMALL.match(hint[1]) or _SHORT.match(hint[1])):
                candidates = sorted(candidates, key=lambda p: p.size_mm,
                                    reverse=bool(_LARGE.match(hint[1]) or _LONG.match(hint[1])))
        support_match = None
        if kind == "washer" and not (_TRAY.search(context) or _HOLE.search(context) or _POCKET.search(context)):
            sw = _SUPPORT_WORDS.search(context)
            noun = _KIND.search(context)
            if sw and noun and _kind(noun[1]) == "bolt" and sw.start() < noun.start():
                post = re.match(_POST, context[noun.end():])
                support_match = (context[sw.end():noun.end()] + (post[0] if post else ""), context[noun.end():])
            elif re.search(r"\b(?:on|onto|over|around|down)\s+(?:to\s+)?(?:it|that one)\b", context) and steps and \
                    steps[-1].part_id.startswith("bolt"):  # "stand the bolt on its head, then put the washer on it"
                support_match = (" " + steps[-1].part_id.split("_")[1].split("x")[0] + " bolt", "")
        through = bool(_THROUGH.search(context))
        pose = "standing" if (verb.startswith("stand") or _STANDING.search(context)) else ""
        for part in candidates:
            seat_id, on, explicit_seat = "", "", False
            if support_match:
                bases = [p for p in _referents(support_match[0], support_match[1], "bolt", current, tray, seats)]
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
