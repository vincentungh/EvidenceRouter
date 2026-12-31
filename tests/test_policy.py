"""Проверка правил оплаты вызовов на искусственных оценках и тарифах."""

import unittest

import numpy as np

from evidence_router.adaptive import policy
from evidence_router.judge import purchase, training_information


class PolicyTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(82)
        train_size, batch_size, models = 72, 12, 4
        self.g = np.arange(train_size) % 2
        self.h = np.arange(batch_size) % 2
        self.oof = rng.uniform(0.05, 0.95, (train_size, models))
        self.y = (rng.random(self.oof.shape) < self.oof).astype(float)
        self.c = np.full_like(self.y, 0.01)
        for values in (self.y, self.c, self.oof):
            values[self.g == 1, 0] = np.nan
        self.q = rng.uniform(0.35, 0.75, (batch_size, models))
        self.p = np.full_like(self.q, 0.01)
        self.valid = np.ones_like(self.q, bool)
        self.valid[self.h == 1, 0] = False
        self.valid[0, :-1] = False
        self.ratings = rng.uniform(0.05, 0.95, self.q.shape)
        self.seen = np.zeros_like(self.valid)
        self.observed = np.zeros_like(self.q)
        self.inputs = (
            self.y,
            self.c,
            self.g,
            self.oof,
            self.q,
            self.p,
            np.ones(batch_size),
            self.h,
            self.valid,
            self.buy,
        )

    def buy(self, rows, models):
        for row, model in zip(rows, models, strict=True):
            self.assertTrue(self.valid[row, model])
            self.assertFalse(self.seen[row, model])
            self.seen[row, model] = True
            self.observed[row, model] = self.ratings[row, model]
        return self.observed[rows, models]

    def test_policy_returns_only_paid_answers(self):
        selected = policy(*self.inputs, budget=0.205, seed=7)
        self.assertTrue(self.seen[np.arange(len(self.q)), selected].all())
        self.assertEqual(selected[0], self.q.shape[1] - 1)
        self.assertGreater(self.seen.sum(), len(self.q))
        self.assertLessEqual(self.p[self.seen].sum(), 0.205)

    def test_purchase_adds_witnesses_without_rebuying(self):
        train_size, models = self.y.shape
        pair = np.random.default_rng(11).random((train_size, models, models, 16))
        information = training_information(self.g, self.y, pair)
        purchase(0.125, *self.inputs, self.seen, self.observed, 0.245, 7, information)
        self.assertTrue(self.seen.any(1).all())
        self.assertGreater(self.p[self.seen].sum(), 0.125)
        self.assertLessEqual(self.p[self.seen].sum(), 0.245)
        np.testing.assert_array_equal(self.observed, np.where(self.seen, self.ratings, 0))


if __name__ == "__main__":
    unittest.main()
