"""Проверка направления сравнения и независимости пары от других ответов."""

import unittest

import numpy as np

from evidence_router.align import FIELDS, pairrow


class AlignmentTests(unittest.TestCase):
    def test_direction_and_independence(self):
        prompt = "Who won?"
        short = "André Luiz"
        long = "Andre Luiz was the official champion, according to the register."
        pairs = pairrow((prompt, [short, long, None]))
        self.assertEqual(pairs.shape, (3, 3, len(FIELDS)))
        self.assertEqual(pairs.dtype, np.float32)
        for k in ("core_support", "entity_support", "phrase_support"):
            self.assertEqual(pairs[0, 1, FIELDS.index(k)], 1)
        self.assertLess(pairs[1, 0, 0], pairs[0, 1, 0])
        self.assertFalse(pairs[2].any())
        self.assertFalse(pairs[:, 2].any())
        self.assertFalse(pairs.diagonal(axis1=0, axis2=1).any())
        other = pairrow((prompt, [short, long, "A very different claim"]))
        np.testing.assert_array_equal(pairs[:2, :2], other[:2, :2])
        np.testing.assert_array_equal(pairs[0, 1], pairrow((prompt, [long, short]))[1, 0])

    def test_numeric_equivalence_and_conflict(self):
        prompt = "When was the agency formed?"
        for a, b in [
            ("January 1, 2024", "It started operations on 2024-01-01"),
            ("25%", "It was 0.25."),
            ("2,505", "2505"),
        ]:
            with self.subTest(a=a, b=b):
                row = pairrow((prompt, [a, b]))[0, 1]
                self.assertEqual(row[FIELDS.index("numeric_support")], 1)
                self.assertEqual(row[FIELDS.index("numeric_conflict")], 0)
        conflict = pairrow((prompt, ["2024", "2023"]))[0, 1]
        self.assertEqual(conflict[FIELDS.index("numeric_conflict")], 1)

    def test_negation(self):
        row = pairrow(
            ("Who founded the company?", ["José Carlos", "Not Jose Carlos, but Ramon Cruz."])
        )[0, 1]
        self.assertEqual(row[FIELDS.index("negated_support")], 1)
        self.assertEqual(row[FIELDS.index("entity_support")], 0)
        self.assertEqual(row[FIELDS.index("core_support")], 0)

    def test_prompt_numbers_are_not_corroboration(self):
        row = pairrow(
            ("Which city was hit in 2022?", ["Seville in 2022.", "2022 saw a strike in Berlin"])
        )[0, 1]
        self.assertEqual(row[FIELDS.index("entity_conflict")], 1)
        self.assertEqual(row[FIELDS.index("core_support")], 0)
