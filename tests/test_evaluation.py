"""Проверка пересчёта на искусственных данных с двумя версиями одного вопроса."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evidence_router.evaluation import evaluate


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.log = self.root / "журнал.csv"
        folder = self.root / "matrices"
        folder.mkdir()
        self.path = folder / "records.npz"
        seeds = (42, 999, 2024, 2025, 3407)
        # Номер 7 встречается дважды. Модель А доступна только в первой версии.
        scores = np.array(
            [
                [1, np.nan, np.nan],
                [np.nan, 0, 1],
                [0.5, 0, 1],
                [1, 0, 0.5],
                [1, 1, 0],
                [0, 1, 0],
            ]
        )
        test = np.tile(np.arange(len(scores)) < 4, (5, 1))
        self.data = {
            "task": np.array(["счёт", "счёт", "счёт", "текст", "счёт", "текст"]),
            "index": np.array([7, 7, 8, 1, 9, 2]),
            "splits": np.array(["тест"] * len(scores)),
            "seeds": np.array(seeds),
            "models": np.array(["А", "Б", "В"]),
            "y": scores,
            "c": np.where(np.isfinite(scores), [0.1, 0.2, 0.4], np.nan),
            "eligible": np.isfinite(scores),
            "train": ~test,
            "test": test,
        }
        np.savez(self.path, **self.data)
        self.rows = [
            [seed, task, index, final, "тест", "основная", calls]
            for seed in seeds
            for task, index, final, calls in (
                ("счёт", 7, "А", '["А"]'),
                ("счёт", 7, "Б", '["Б","В"]'),
                ("счёт", 8, "А", '["Б","А"]'),
                ("текст", 1, "А", '["А"]'),
            )
        ]

    def write(self, rows):
        with self.log.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(("seed", "dataset", "index", "model", "split", "config", "calls"))
            writer.writerows(rows)

    def test_weighting_partial_credit_and_cost(self):
        """У наборов разный размер, но одинаковый вес в итоговой точности."""
        self.write(self.rows + [row[:5] + ["другая", row[6]] for row in self.rows])
        result = evaluate(self.root, self.log)
        json.dumps(result, ensure_ascii=False, allow_nan=False)
        self.assertEqual(result["decision_count"], 40)
        self.assertEqual(len(result["configs"]), 2)
        for config in result["configs"]:
            self.assertEqual(config["macro_accuracy"], 0.75)
            self.assertAlmostEqual(config["usd_total"], 1.1)
            self.assertEqual(config["avg_calls"], 1.5)
            self.assertEqual(len(config["seeds"]), 5)
            split = config["seeds"][0]
            self.assertEqual(split["tasks"], {"счёт": 0.5, "текст": 1.0})
            self.assertEqual(split["total_calls"], 6)
            self.assertEqual(split["queries"], 4)

    def test_all_splits_and_each_configuration_must_be_complete(self):
        for rows in (
            [],
            self.rows[:-1],
            self.rows[4:],
            self.rows + [self.rows[1]],
            self.rows + [self.rows[0][:5] + ["лишняя", '["А"]']],
        ):
            with self.subTest(size=len(rows)):
                self.write(rows)
                with self.assertRaises(ValueError):
                    evaluate(self.root, self.log)

    def test_invalid_calls_and_unknown_keys(self):
        for column, value in (
            (0, 0),
            (1, "другая"),
            (2, 9),
            (3, "В"),
            (4, "архив"),
            (5, ""),
            (6, '["А","А"]'),
            (6, '["А","Б"]'),
            (6, '["А","нет"]'),
            (6, '["Б"]'),
            (6, '["А",3]'),
            (6, "[]"),
            (6, "null"),
            (6, "["),
        ):
            with self.subTest(column=column, value=value):
                changed = self.rows[0].copy()
                changed[column] = value
                self.write([changed, *self.rows[1:]])
                with self.assertRaisesRegex(ValueError, "Строка 2"):
                    evaluate(self.root, self.log)

    def test_extra_splits_use_their_own_questions(self):
        """По одному вопросу в каждом наборе гарантирует его попадание в проверку."""
        data = self.data.copy()
        for key in ("task", "index", "splits", "y", "c", "eligible"):
            data[key] = data[key][[0, 3]]
        data["test"] = np.ones((5, 2), bool)
        data["train"] = ~data["test"]
        np.savez(self.path, **data)
        seeds = (314159, 271828, 161803, 141421, 173205)
        self.write([[seed, *self.rows[i][1:]] for seed in seeds for i in (0, 3)])
        config = evaluate(self.root, self.log, more=True)["configs"][0]
        self.assertEqual({row["seed"] for row in config["seeds"]}, set(seeds))
        self.assertEqual(config["macro_accuracy"], 1.0)
        self.assertAlmostEqual(config["usd_total"], 0.2)
        with self.assertRaises(ValueError):
            evaluate(self.root, self.log)

    def test_inconsistent_costs_are_rejected(self):
        self.write(self.rows)
        for cost in (-1.0, np.nan, np.inf):
            with self.subTest(cost=cost):
                self.data["c"][0, 0] = cost
                np.savez(self.path, **self.data)
                with self.assertRaises(ValueError):
                    evaluate(self.root, self.log)


if __name__ == "__main__":
    unittest.main()
