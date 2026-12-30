"""CPU-only tests for the projection study's switching and ordering."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import stage_targets as stage
from heads import Route, plan, probes


class Tests(unittest.TestCase):
    def test_probe_alignment(self):
        from verify_scores import delivered

        def block(*args):
            return [[i, i, 0.0] for i in args]

        records = {
            "case": "example",
            "temperature": 0,
            "ids": [10, 2, 5, 4],
            "generated": 4,
            "chunks": [(1, 1), (2, 3), (3, 4)],
            "scores": [block(10), block(2, 5, 6), block(4, 8, 9), block(1, 1, 1)],
        }
        self.assertEqual(delivered(records), block(10, 2, 5, 4))
        with self.assertRaises(AssertionError):
            delivered(dict(records, ids=[10, 2, 5, 6]))
        with self.assertRaises(AssertionError):
            delivered(dict(records, scores=records["scores"][:2]))

    def test_rows(self):
        items = stage.deck()
        jobs = list(plan(items))
        self.assertEqual(len(jobs), 180)
        self.assertEqual(sum(len(order) for _, order, _ in jobs), 576)
        self.assertTrue(all(i["cap"] == 64 for i in probes(items)))
        ids = (
            stage.writing.proof.inputs(list(stage.stage.prompts()))
            | stage.writing.load()[1]
        )
        for item in items:
            n = len(ids[item["case"]])
            self.assertLessEqual(n, 640)
            self.assertLessEqual(n + item["cap"] + 7, 2048)
        labels = Counter((r["group"], arm) for r, order, _ in jobs for arm in order)
        self.assertEqual(labels["checks", "sprint@4"], 60)
        self.assertEqual(labels["new-edits", "sprint@6"], 0)
        self.assertEqual(labels["writing", "tied@6"], 48)
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "test"
            stage.build(folder)
            self.assertEqual(json.loads((folder / "prompts.json").read_text()), items)
            self.assertIn("heads.py", (folder / "run.sh").read_text())

    def test_no_leak(self):
        native = NS(embedding=lambda layer, x: x, apply=lambda layer, x: "original")
        layer = NS(
            quant_method=NS(original_projection=native, apply=lambda layer, x: "fast")
        )
        model = NS(has_unfinished_requests=lambda: False)
        r = Route(layer)
        layer.quant_method = r
        x = NS(ndim=2, shape=(5, 2560))

        def measure(*args):
            self.assertEqual(r.embedding(layer, 123), 123)
            with self.assertRaises(ValueError):
                r.measure(model, None, 2, {}, "sprint@4")
            return {"result": r.apply(layer, x)}

        with patch.object(stage.heads.lab, "measure", measure):
            for arm, value in (
                ("tied@6", "original"),
                ("sprint@4", "fast"),
                ("tied@4", "original"),
            ):
                out = r.measure(model, None, 0, {}, arm)
                self.assertEqual(out["result"], value)
                self.assertEqual(out["projection_calls"], {5: 1})
                self.assertIsNone(r.scorer)
        with (
            patch.object(stage.heads.lab, "measure", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            r.measure(model, None, 0, {}, "sprint@6")
        self.assertIsNone(r.scorer)
        with self.assertRaises(RuntimeError):
            r.apply(layer, x)
        with self.assertRaises(ValueError):
            r.measure(model, None, 0, {}, "sprint@6", True)
