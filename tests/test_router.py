"""Проверки доступа к отдельным ответам и их парам."""

import unittest

import numpy as np
from numpy.testing import assert_array_equal

from evidence_router.router import Panel


class PanelTest(unittest.TestCase):
    def setUp(self):
        self.valid = np.array([[True, True, False], [True, True, True]])
        base = np.array([[0.5, np.nan, np.nan], [0.5, np.nan, 0.4]])
        self.panel = Panel(self.valid, base, base.copy())

    def test_no_unavailable_or_duplicate_calls(self):
        with self.assertRaises(ValueError):
            self.panel.buy([0], [2])
        with self.assertRaises(ValueError):
            self.panel.buy([0, 0], [0, 0])
        self.assertFalse(self.panel.mask.any())
        self.panel.buy([0], [0])
        with self.assertRaises(ValueError):
            self.panel.buy([0], [0])
        self.assertEqual(self.panel.calls, [[0], []])

    def test_only_paid_features_reach_the_judge(self):
        self.panel.buy([0, 1], [0, 0])
        self.panel.buy([1], [2])
        pair = np.full((3, 3, 3, 1), np.nan)
        traits = np.full((3, 3, 1), np.nan)
        test = np.array([2, 0])
        for i, row in enumerate(test):
            for j in self.panel.calls[i]:
                traits[row, j, 0] = 1
                pair[row, j, self.panel.calls[i], 0] = 1

        def judge(groups, prior, scores, mask, signals, reason):
            self.assertTrue(np.isfinite(scores).all())
            assert_array_equal(signals[..., 0], mask[:, :, None] & mask[:, None, :])
            assert_array_equal(reason[..., 0], mask)
            assert_array_equal(reason[..., 1], np.zeros_like(scores))
            return np.array([[0, 100, 100], [0, 100, 1]])

        winners = self.panel.rerank(judge, None, None, pair, traits, test)
        assert_array_equal(winners, [0, 2])
        self.assertEqual(self.panel.calls, [[0], [0, 2]])
