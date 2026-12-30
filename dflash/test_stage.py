"""Offline checks for the DFlash stage, assignment and proposal counter."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fetch
import prepare
from prepare import parallel


class Stage(unittest.TestCase):
    def test_headers(self):
        tokens = {"layers.0.fc.weight_packed": {}}
        self.assertEqual(fetch.inspect(tokens), {"tensors": 1, "packed": 1})
        for name in (
            "lm_head.weight",
            "model.embed_tokens.weight",
            "mask_hidden",
            "t2d",
            "d2t",
        ):
            with self.assertRaises(ValueError):
                fetch.inspect({**tokens, name: {}})
        with self.assertRaises(ValueError):
            fetch.inspect({"layers.0.fc.weight": {}})

    def test_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stage"
            prepare.prepare(path)
            names = set()
            for line in (path / "SHA256SUMS").read_text().splitlines():
                digest, file = line.split("  ", 1)
                self.assertNotIn("/", file)
                self.assertEqual(
                    hashlib.sha256((path / file).read_bytes()).hexdigest(), digest
                )
                names.add(file)
            self.assertEqual(names, {p.name for p in path.iterdir()} - {"SHA256SUMS"})
            self.assertNotIn("rake_align.py", names)
            self.assertTrue(
                all(not s.endswith((".safetensors", ".bin", ".pt")) for s in names)
            )
            self.assertNotIn(
                "experimental_head", (path / "draft_marlin.py").read_text()
            )
            self.assertNotIn("RAKE_PROFILE=", (path / "run.sh").read_text())
            self.assertEqual(
                list(json.loads((path / "orders.json").read_text())), ["output"]
            )
            records = json.loads((path / "prompts.json").read_text())
            self.assertEqual(len(records), 102)
            self.assertTrue(
                all(
                    set(r) == {"case", "group", "prompt", "seed", "temperature", "cap"}
                    for r in records
                )
            )

    def test_schedule(self):
        items = prepare.deck()
        jobs = list(parallel.plan(items))
        self.assertEqual(len(jobs), 204)
        for item in items:
            first, second = [job for job in jobs if job[0]["case"] == item["case"]]
            self.assertEqual(tuple(reversed(first[1])), second[1])
            self.assertIn("full", first[1])
            self.assertEqual("output+input" in first[1], item["group"] == "new-edits")
            self.assertEqual(
                second[0]["seed"] - first[0]["seed"],
                100003 if item["temperature"] else 0,
            )
        for width in parallel.BUDGETS:
            cfg = parallel.settings(Path("placeholder"), width)
            self.assertFalse(cfg["trust_remote_code"] or cfg["enable_prefix_caching"])
            self.assertEqual(cfg["speculative_config"]["method"], "dflash")
            self.assertEqual(cfg["speculative_config"]["num_speculative_tokens"], width)

    def test_call_guard(self):
        counts = SimpleNamespace()
        bank = SimpleNamespace(calls=counts)
        for label, hits in (
            ("full", [4, 0]),
            ("output", [0, 6]),
            ("output+input", [0, 7]),
        ):
            values = iter(([0, 0], hits))
            counts.tolist = lambda vals=values: next(vals)
            with patch.object(parallel.lab, "measure", return_value={}):
                self.assertEqual(
                    parallel.measure(None, bank, 0, {}, label, 7)["projection_calls"],
                    hits,
                )
        values = iter(([0, 0], [0, 1]))
        counts.tolist = lambda: next(values)
        with (
            patch.object(parallel.lab, "measure", return_value={}),
            self.assertRaises(RuntimeError),
        ):
            parallel.measure(None, bank, 0, {}, "full", 7)
