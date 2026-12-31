"""Локальные тесты на синтетических примерах без ответов и оценок из тестовой выборки."""

import io
import json
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evidence_router import data, features


class ReleaseTest(unittest.TestCase):
    def test_archive_digest_is_checked_before_parsing(self):
        with TemporaryDirectory() as folder:
            archive = Path(folder) / "invalid.tar.gz"
            archive.write_bytes(b"not the published archive")
            cache = Path(folder) / "out"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                data.prepare(archive, cache)
            self.assertFalse(cache.exists())

    def test_visible_content(self):
        turns = [
            {"role": "user", "content": "prompt"},
            {"role": "assistant", "content": "first"},
            {"role": "tool", "content": "unexpected observation"},
            {"role": "assistant", "content": None, "tool_calls": [{}]},
            {"role": "assistant", "content": "second"},
        ]
        self.assertEqual(data.visible(turns), "first\nsecond")
        self.assertEqual(data.visible("Generation failed: timeout"), "")
        self.assertEqual(data.visible(None), "")
        self.assertEqual(data.visible("raw reply"), "raw reply")

    def test_latest_non_demo_version_preserves_partial_credit(self):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as tar:
            for stamp, raw, demo in (
                ("20250302", "new", False),
                ("20250301", "old", False),
                ("20250303", "demo", True),
            ):
                run = {
                    "dataset_name": "aime",
                    "model_name": "gpt-5",
                    "split": "hybrid",
                    "demo": demo,
                    "records": [
                        {"index": 1, "prompt": "α", "raw_output": raw, "score": 0.5, "cost": 0.013},
                        {
                            "index": 2,
                            "prompt": "β",
                            "prediction": "hidden",
                            "score": None,
                            "cost": 0.007,
                        },
                    ],
                }
                encoded = json.dumps(run).encode()
                entry = tarfile.TarInfo(f"bench-release/aime/hybrid/gpt-5/run-{stamp}_120000.json")
                entry.size = len(encoded)
                tar.addfile(entry, io.BytesIO(encoded))
        stream.seek(0)
        with TemporaryDirectory() as folder:
            cache = Path(folder)
            runs = data._stream_release(stream, cache)
            self.assertEqual(len(runs), 1)
            path = cache / runs[0]["file"]
            with path.open(encoding="utf8") as f:
                self.assertEqual(
                    [json.loads(line) for line in f],
                    [[1, "α", "new", 0.5, 0.013], [2, "β", "", 0, 0.007]],
                )
            rows, scores, fees, blocks = data._encode_run((path, 2))
            self.assertEqual(rows, [(1, "α"), (2, "β")])
            np.testing.assert_equal(scores, [0.5, 0.0])
            np.testing.assert_equal(fees, [0.013, 0.007])
            self.assertEqual([b.shape for b in blocks], [(2, 61), (2, 25), (2, 77)])

    def test_split_groups_and_original_id_exclusion(self):
        prompts = ["same", "same", "variant A", "variant B", "other", "last"]
        indices = [1, 2, 3, 3, 4, 5]
        train, test = data.split_masks(["a"] * 6, indices, ["test"] * 6, prompts)
        self.assertEqual(test.shape, (5, 6))
        np.testing.assert_equal(test[:, 0], test[:, 1])
        self.assertFalse((train & test).any())
        self.assertTrue((test[:, 2] ^ test[:, 3]).any())
        for tr, te in zip(train, test):
            self.assertFalse(set(np.array(indices)[tr]) & set(np.array(indices)[te]))


class FeatureTest(unittest.TestCase):
    def test_constant_column_order_and_empty_response(self):
        self.assertEqual(len(features.question("")), 136)
        self.assertEqual(features.question("Δ")[:2], [1, 2])
        reply, novelty, style = features.response_features("base token", "")
        self.assertEqual((len(reply), len(novelty), len(style)), (61, 25, 77))
        self.assertEqual(style[6], -1)
        self.assertTrue(np.isfinite(np.concatenate([reply, novelty, style])).all())

    def test_reply_features_use_only_the_answer_after_thinking(self):
        question = "shared words"
        answer = "shared fact. Confidence: 85%"
        raw = "<think>unused words</think>" + answer
        reply, novelty, style = features.response_features(question, raw)
        self.assertAlmostEqual(reply[0], np.log1p(len(answer)))
        self.assertAlmostEqual(reply[24], np.log1p(len(raw)))
        self.assertEqual(novelty[:2], [2, 1])
        self.assertEqual(style[6], 85.0)
        self.assertEqual(style[7], len(answer) / (len(raw) + 1))


if __name__ == "__main__":
    unittest.main()
