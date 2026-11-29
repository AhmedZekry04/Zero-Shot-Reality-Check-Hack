"""Regression tests for the rule parser's generalisation (hidden tasks phrase instructions like the public pools,
with variations): hand-written probes, distractor sentences, the fresh blind set, and generated in-style
instructions on both vocabularies.  PYTHONPATH=. python -m unittest tools.test_instruction_parser"""
import unittest

from policy.instruction_parser import parse_instruction
from tools import parser_bench
from tools.parser_cases import (B16, B24, B30, CASES, CN16, CW20, FRESH_CASES, N24, N30, N36, ORDERED, SEATS,
                                    TEST_CASES, W33, T, b16, b24, b30, n24, n30, n36, w33)

PROBES = [
    ("After seating the nut in its hex pocket, insert the bolt into its matching hole.", [B24, N30, CN16], [T(n30, "hex_m30"), T(b24, "bore_m24")]),
    ("Insert the bolt into its matching hole after seating the nut in its hex pocket.", [B24, N30, CN16], [T(n30, "hex_m30"), T(b24, "bore_m24")]),
    ("Seat the nut in its hex pocket once the bolt is in its hole.", [B24, N30], [T(b24, "bore_m24"), T(n30, "hex_m30")]),
    ("Before seating the nut in its pocket, put the bolt in the tray.", [B24, N30], [T(b24, "tray"), T(n30, "hex_m30")]),
    ("Insert the bolt into its hole, but first lay the washer over the M24 hole.", [B24, W33], [T(w33, "bore_m24"), T(b24, "bore_m24")]),
    ("Insert the medium bolt into its matching hole.", [B16, B24, B30], [T(b24, "bore_m24")]),
    ("Insert the middle-sized bolt into the hole that matches its size.", [B16, B24, B30], [T(b24, "bore_m24")]),
    ("Seat the second-largest nut in its pocket.", [N24, N30, N36], [T(n30, "hex_m30")]),
    ("Put the 16 mm bolt in its matching hole.", [B16, B24], [T(b16, "bore_m16")]),
    ("Insert the 50 mm long bolt into its hole.", [B16, B30], [T(b16, "bore_m16")]),
    ("Seat nut M24 in pocket M24.", [N24, N36], [T(n24, "hex_m24")]),
    ("Rest the washer over the largest hole.", [W33], [T(w33, "bore_m30")]),
    ("Align the washer over the smallest hole.", [W33], [T(w33, "bore_m16")]),
    ("Put the washer over the middle hole.", [W33], [T(w33, "bore_m24")]),
    ("Put the M36 nut and the M24 nut in their hex pockets.", [N24, N36, CN16], [T(n36, "hex_m36"), T(n24, "hex_m24")]),
    ("Put the M24 and M30 nuts in their pockets.", [N24, N30, N36], [T(n24, "hex_m24"), T(n30, "hex_m30")]),
    ("Put the nut and the washer in the tray.", [N30, W33, CN16, CW20], [T(n30, "tray"), T(w33, "tray")]),
    ("Insert the bolt nearest the fixture into its hole.", [B16, B30], [T(b30, "bore_m30")]),
    ("Insert the M24 bolt into its hole without moving the M16 bolt.", [B16, B24], [T(b24, "bore_m24")]),
    ("Insert the bolt into the fixture.", [B24], [T(b24, "bore_m24")]),
    ("Put the nut away.", [N30], [T(n30, "tray")]),
    ("Seat the nut in its pocket. The M16 bolt stays where it is.", [N30, B16], [T(n30, "hex_m30")]),
    ("Leave the larger nut alone and seat the smaller one in its pocket.", [N24, N36], [T(n24, "hex_m24")]),
    ("Pick up the bolt and place it in the tray.", [B30], [T(b30, "tray")]),
    ("Put the bolt in the tray, then the nut.", [B24, N30], [T(b24, "tray"), T(n30, "tray")]),
    ("Stand the shorter bolt on its head in the tray, then put the washer on it.", [B16, B24, W33],
     [T(b16, "tray", "", "standing"), T(w33, "", b16)]),
    ("Insert both bolts into their matching holes, the larger one first.", [B16, B24], [T(b24, "bore_m24"), T(b16, "bore_m16")]),
    ("Insert the bolt with the larger diameter into its hole.", [B16, B24], [T(b24, "bore_m24")]),
    ("Seat the largest nut in its hex pocket.", [N24, N30, N36], [T(n36, "hex_m36")]),
    ("Seat the smallest of the three nuts in its pocket.", [N24, N30, N36], [T(n24, "hex_m24")]),
    ("Put the nut that is closer to the tray in its hex pocket.", [N24, N36], [T(n24, "hex_m24")]),
    ("Place the washer flat over the hole that matches the M24 bolt.", [W33, B24, B30], [T(w33, "bore_m24")]),
    ("Stand the longer bolt upright in the tray.", [B16, B30], [T(b30, "tray", "", "standing")]),
    ("Insert the larger bolt into its hole, and seat the smaller nut in its pocket.", [B16, B24, N24, N30],
     [T(b24, "bore_m24"), T(n24, "hex_m24")]),
    ("Slide the washer down over the standing bolt, then put the nut in the tray.", [W33, B24, N30],
     [T(w33, "", b24), T(n30, "tray")]),
    ("Please insert the smaller bolt into the hole that matches its size.", [B16, B24], [T(b16, "bore_m16")]),
    ("Could you seat the nut in its hex pocket?", [N30, CN16], [T(n30, "hex_m30")]),
    ("Kindly put the washer in the tray, then insert the bolt into its matching hole.", [W33, B24, CW20],
     [T(w33, "tray"), T(b24, "bore_m24")]),
]
PROBES += [  # a base-form verb ending in -ing/-ed starts the main clause after a leading "After/Before ..." clause
    ("After standing the bolt upright in the tray, head down, bring the nut down in the tray.", [B30, N36],
     [T(b30, "tray", "", "standing"), T(n36, "tray")]),
    ("Before placing the bolt in the tray, standing upright on its head, bring the washer in the bin.", [B24, W33],
     [T(w33, "tray"), T(b24, "tray", "", "standing")]),
]
# Review findings (team lead): "neither ... nor ..." = the middle part; coordinated modifiers = one part each.
COORDINATION = [
    ("Seat the nut that is neither the largest nor the smallest in its hex pocket.", [N24, N30, N36], [T(n30, "hex_m30")]),
    ("Seat the smallest and the largest nuts in their hex pockets.", [N24, N30, N36, CN16],
     [T(n24, "hex_m24"), T(n36, "hex_m36")]),
    ("Put the smallest and the largest nuts in their matching pockets.", [N24, N30, N36, CN16],
     [T(n24, "hex_m24"), T(n36, "hex_m36")]),
    ("Seat the nut that is neither the smallest nor the largest in its pocket.", [N24, N30, N36, CN16], [T(n30, "hex_m30")]),
    ("Insert the bolt that is neither the longest nor the shortest into its hole.", [B16, B24, B30], [T(b24, "bore_m24")]),
    ("Put the nut that is not the largest or the smallest in the tray.", [N24, N30, N36], [T(n30, "tray")]),
    ("Seat the nut that is not the largest in its pocket.", [N24, N36], [T(n24, "hex_m24")]),
    ("Insert the bolt that is not the shortest into its hole.", [B16, B24], [T(b24, "bore_m24")]),
    ("Put the nut which is not the smallest in the tray.", [N30, N36, CN16], [T(n36, "tray")]),
    ("Seat the smallest and largest nuts in their hex pockets.", [N24, N30, N36], [T(n24, "hex_m24"), T(n36, "hex_m36")]),
    ("Seat both the smallest and the largest nut in their pockets.", [N24, N30, N36], [T(n24, "hex_m24"), T(n36, "hex_m36")]),
    ("Put the M24 and the M36 nuts in their hex pockets.", [N24, N30, N36], [T(n24, "hex_m24"), T(n36, "hex_m36")]),
    ("Insert the shortest and the longest bolts into their holes.", [B16, B24, B30], [T(b16, "bore_m16"), T(b30, "bore_m30")]),
    ("Put the smaller and the larger nut in the tray.", [N24, N36, CN16], [T(n24, "tray"), T(n36, "tray")]),
    ("Seat the medium and the largest nuts in their pockets.", [N24, N30, N36], [T(n30, "hex_m30"), T(n36, "hex_m36")]),
    ("Seat the smallest nut and the largest nut in their hex pockets.", [N24, N30, N36], [T(n24, "hex_m24"), T(n36, "hex_m36")]),
    ("Seat the larger and heavier nut in its pocket.", [N24, N36], [T(n36, "hex_m36")]),
    ("Seat the smallest and the largest nuts in their hex pockets, then put the washer in the tray.",
     [N24, N30, N36, W33], [T(n24, "hex_m24"), T(n36, "hex_m36"), T(w33, "tray")]),
]
DISTRACTORS = [
    ("The bolts are lying on the table. Insert the smaller one into its hole.", [B16, B24], [T(b16, "bore_m16")]),
    ("There are two nuts on the table; put the larger one in the tray.", [N24, N36], [T(n36, "tray")]),
    ("The tray is to the left of the fixture. Put the nut in the tray.", [N30, CN16], [T(n30, "tray")]),
    ("Insert the bolt into its hole; the nut stays in the tray.", [B24, N30], [T(b24, "bore_m24")]),
    ("Put the nut in its pocket, not in the tray.", [N30], [T(n30, "hex_m30")]),
    ("Put the nut in the tray, not in its pocket.", [N30], [T(n30, "tray")]),
    ("Insert the bolt into its hole. The washer is clutter; ignore it.", [B24, W33], [T(b24, "bore_m24")]),
    ("Only the larger nut should be moved: put it in the tray.", [N24, N30], [T(n30, "tray")]),
    ("Put the bolt in the tray. Nothing else needs to move.", [B24, N30], [T(b24, "tray")]),
    ("Insert the bolt into the hole that matches its size, keeping the nut where it is.", [B24, N30], [T(b24, "bore_m24")]),
    ("Move the nut to the tray and keep the bolt where it is.", [B24, N30], [T(n30, "tray")]),
    ("Use the gripper to place the washer in the tray.", [W33, CW20], [T(w33, "tray")]),
    ("Grasp the nut by its sides and put it in its hex pocket.", [N36, CN16], [T(n36, "hex_m36")]),
    ("Pick up the bolt by its head and insert it into its matching hole.", [B30], [T(b30, "bore_m30")]),
    ("Put the bolt in its hole. Be careful not to knock over the nut.", [B24, N30], [T(b24, "bore_m24")]),
    ("Do not touch anything.", [B16, B24], []),
    ("Leave the smaller bolt alone.", [B16, B24], []),
    ("Insert the M20 screw into its hole.", [B16, B24], []),
]


def plan(text, inv):
    return [(s.part_id, s.target_seat_id, s.on_part_id, s.pose) for s in parse_instruction(text, inv, SEATS)]


def correct(text, got, want):
    return got == want if ORDERED.search(text.lower()) else sorted(got) == sorted(want)


class GeneralisationTest(unittest.TestCase):
    def check_all(self, cases, minimum=None):
        misses = [(t, plan(t, i), w) for t, i, w in cases if not correct(t, plan(t, i), w)]
        if minimum is None:
            self.assertEqual(misses, [])
        else:
            self.assertGreaterEqual(len(cases) - len(misses), minimum, misses)

    def test_probes(self):
        self.check_all(PROBES)

    def test_coordination_and_negated_extremes(self):
        self.check_all(COORDINATION)

    def test_distractors(self):
        self.check_all(DISTRACTORS)

    def test_fresh_set(self):
        self.check_all(FRESH_CASES)

    def test_paraphrases(self):  # off-style; misses left to the LLM fallback are typos
        self.check_all(CASES, minimum=88)
        self.check_all(TEST_CASES, minimum=42)

    def test_generated(self):
        for split, seed in (("tune", 11), ("holdout", 1011), ("wild", 2011)):
            gen = parser_bench.Gen(split, seed)
            for _ in range(400):
                text, parts, want, _, ordered = gen.case()
                got = plan(text, parts)
                self.assertEqual(got if ordered else sorted(got), want if ordered else sorted(want), text)


if __name__ == "__main__":
    unittest.main()
