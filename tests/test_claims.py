"""Проверка выделения итогового вывода и симметричности сравнения."""

import unittest

from evidence_router.claims import PAIR, SOLO, compare, extract


class ClaimTests(unittest.TestCase):
    def test_symmetric_comparison(self):
        examples = [
            ("Answer: B", "Answer: $B. Correct\nConfidence: 94%", 1),
            ("Teuvo Kohonen", "It is Teuvo Kohonen.", 1),
            (r"\boxed{\frac{1}{2}}", "0.5", 1),
            ("December 21st, 2025", "21 December 2025", 1),
            ("50%", "0.5", 1),
            ("Yes", "No", -1),
            ("Answer: 9", "Answer: 11", -1),
            ("Answer: B", "Answer: C", -1),
        ]
        for left, right, expected in examples:
            with self.subTest(left=left, right=right):
                a, solo = extract(set(), left)
                b, _ = extract(set(), right)
                self.assertEqual(len(solo), len(SOLO))
                pair = compare(a, b)
                self.assertEqual(len(pair), len(PAIR))
                self.assertEqual(pair, compare(b, a))
                self.assertEqual(pair[0], expected)

    def test_confidence_is_separate_from_claim(self):
        claim, features = extract(set(), "Answer: $B. Correct\nConfidence: 94%")
        self.assertEqual(features[SOLO.index("confidence")], 0.94)
        self.assertEqual(claim.choice, "B")
        self.assertFalse(claim.nums)

    def test_matching_refusals_do_not_count_as_agreement(self):
        refusal, _ = extract(set(), "I don’t know")
        self.assertEqual(compare(refusal, refusal), (0.0,) * len(PAIR))
