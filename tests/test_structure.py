"""Проверка формата фрагментов кода и структурированных ответов."""

import unittest

from evidence_router.structure import FENCE, NAMES, verify


def features(prompt, answer):
    return dict(zip(NAMES, verify(prompt, answer), strict=True))


class StructureTests(unittest.TestCase):
    def test_unified_diff_evidence(self):
        prompt = (
            "[start of a.py]\n1 x = 1\n2 y = 2\n[end of a.py]\nPlease make a patch for git apply."
        )
        patch = "<patch>\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,2 @@\n x = 1\n-y = 2\n+y = 3\n</patch>"
        valid = features(prompt, patch)
        invalid = [
            ("1,2", "1,3", "counts_valid"),
            ("-y = 2", "-z = 9", "removed_seen"),
            (" x = 1", " x = 2", "contiguous_strip"),
            ("a/a.py", "a/b.py", "path_seen"),
        ]
        self.assertEqual(valid["contiguous_exact"], 1)
        self.assertEqual(valid["declared_line_match"], 1)
        for old, new, key in invalid:
            with self.subTest(key=key):
                self.assertEqual(valid[key], 1)
                self.assertEqual(features(prompt, patch.replace(old, new))[key], 0)

    def test_syntax_without_execution(self):
        prompt = "Python program, read stdin, write stdout"
        code = FENCE + "python\nraise RuntimeError('never executed')\n" + FENCE
        self.assertTrue(features(prompt, code)["py_syntax"])
        self.assertFalse(features(prompt, code.replace(")", ""))["py_syntax"])

    def test_choice_consistency(self):
        prompt = "Select one of ABC"
        self.assertFalse(features(prompt, "Answer: D")["choice_valid"])
        self.assertTrue(features(prompt, "Answer: A\nAnswer: B")["choice_conflict"])

    def test_confidence_range(self):
        prompt = "Provide confidence 0% to 100%"
        self.assertEqual(features(prompt, "Confidence: 99%")["confidence_value"], 0.99)
        self.assertFalse(features(prompt, "Confidence: 109%")["confidence_valid"])

    def test_box_and_json_syntax(self):
        self.assertTrue(features(r"Please use \boxed", r"\boxed{\frac{3}{2}}")["box_valid"])
        self.assertTrue(features("output JSON", '{"a":1}')["json_valid"])
        self.assertFalse(features("output JSON", '{"a":1')["json_valid"])

    def test_inapplicable_checks_remain_zero(self):
        self.assertEqual(verify("Ordinary text", "Reply."), [0] * 35)
