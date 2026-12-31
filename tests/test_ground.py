"""Проверка соответствия ответа сведениям и ограничениям из запроса."""

import unittest

from evidence_router.ground import NAMES, ground


def features(prompt, answer):
    return dict(zip(NAMES, ground(prompt, answer), strict=True))


class GroundTests(unittest.TestCase):
    def test_value_identifier_and_negation_drift(self):
        prompt = "Please refund $200 for order QA102. Do not transfer to another agent."
        same = features(
            prompt, "I will refund $200 for order QA102. I will not transfer to another agent."
        )
        drift = features(
            prompt, "We will refund $250 for order QA112. I can transfer you to the agent."
        )
        for key in (
            "money_new",
            "id_digit_drift",
            "same_unit_changed",
            "altered_value_anchor",
            "restriction_mentioned_unnegated",
        ):
            with self.subTest(key=key):
                self.assertGreater(drift[key], same[key])

    def test_unsupported_content(self):
        examples = [
            ("The ratio started at 15%.", "The ratio is now 25%.", "percentage_new"),
            ("Use the field reading_count.", "Here I used result_count.", "symbol_unseen"),
            ('Reference says "red cube".', 'It says "black sphere".', "quoted_unseen"),
            ("Read the reference", "Read https://example.org/abc", "citation_new"),
        ]
        for prompt, answer, key in examples:
            with self.subTest(key=key):
                self.assertEqual(features(prompt, answer)[key], 1)

    def test_repeated_lines(self):
        output = features("Tell me about flowers", "A rose appears red in sunlight.\n" * 2)
        self.assertEqual(output["lines_repeated"], 0.5)

    def test_missing_reply(self):
        self.assertEqual(ground("Question", ""), [0] * 35)
