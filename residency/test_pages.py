"""Offline checks. No /proc reads, live service or locked pages needed."""

import copy
import itertools
import unittest
from pathlib import Path
from unittest.mock import patch

import analyse
import pages


class Tests(unittest.TestCase):
    def test_intervals(self):
        for bits in range(256):
            ids = {i for i in range(8) if bits & (1 << i)}
            chunks = list(pages.intervals(ids))
            self.assertEqual(
                sorted(ids),
                [p for first, size in chunks for p in range(first, first + size)],
            )
            self.assertTrue(
                all(i + n < j for (i, n), (j, _) in itertools.pairwise(chunks))
            )
        self.assertTrue(pages.SO.fullmatch("libtorch.so.2"))
        self.assertTrue(pages.SO.fullmatch("python3.12"))
        for path in [
            "tokenizer.json",
            "model.safetensors",
            ".local",
            "foo.so/../secret",
            "config",
        ]:
            self.assertFalse(pages.SO.fullmatch(path))

    def test_zero_budget_or_wrong_file_fails_without_mapping(self):
        class Library:
            def mmap(self, *a):
                raise AssertionError("Unexpected mapping")

        with (
            patch.object(pages, "functions", return_value=Library()),
            patch.object(
                pages.resource, "getrlimit", return_value=(pages.BUDGET, pages.BUDGET)
            ),
            patch.object(pages, "available", return_value=4 * 1024 * pages.MIB),
            pages.Hold() as h,
        ):
            with self.assertRaises(ValueError):
                h.pin({}, 0)
            with self.assertRaises(ValueError):
                h.pin({(1, 2, 3, "/not-a-library.txt"): [0]})
            self.assertEqual(h.views, [])
            self.assertEqual(h.size, 0)

    def test_probe_contract(self):
        path = Path(__file__).resolve().parent / "data/pilot.jsonl"
        plain, held = analyse.rows(path)
        for r in (plain, held):
            analyse.check(r)
        for field in ["idle_s", "kept_bytes", "views"]:
            bad = {**held, field: 0}
            with self.assertRaises(AssertionError):
                analyse.check(bad)
        extra = copy.deepcopy(plain)
        extra["counts"]["request_prefill_time_seconds_count"] = 2
        with self.assertRaises(AssertionError):
            analyse.check(extra)


if __name__ == "__main__":
    unittest.main()
