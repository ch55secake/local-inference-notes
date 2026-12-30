"""Independent small examples for the token policies and request isolation."""

import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import deck
import head_results
import original
import policy
import selector
import stability
import stage_lookup
import stage_original
import trial
import wide


def search(source, answer, width, mode):
    """Independent dense scan using only visible tokens at each step."""
    full = source + answer
    result = [1]
    while result[-1] < len(answer):
        start = result[-1]
        seen = full[: len(source) + start]
        if mode == "weighted":

            def score(p, start=start, seen=seen):
                return sum(
                    2 + 4 * (i <= 3) + 2 * (i == 1)
                    for i in range(1, min(start, p, 12) + 1)
                    if source[p - i] == seen[-i]
                )

            weight, pos = max((score(p), p) for p in range(len(source)))
            draft = source[pos : pos + width] if weight else []
        else:
            where = seen if mode == "native" else source
            matches = [
                (n, p)
                for n in range(1, 6)
                for p in range(n, len(where))
                if where[p - n : p] == seen[-n:]
            ]
            pos = max(matches, default=(0, 0))[1]
            draft = where[pos : pos + width] if pos else []
        draft += [seen[-1]] * (width - len(draft))
        for i, t in enumerate(draft):
            if len(answer) <= start + i or answer[start + i] != t:
                break
        else:
            i = width
        result.append(min(len(answer), start + i + 1))
    return result


class Replay(unittest.TestCase):
    def test_positions_across_different_blocks(self):
        r = {
            "k": 2,
            "ids": [4, 3, 2, 1, 5, 8],
            "chunks": [(0, 1), (1, 4), (2, 5), (3, 6)],
        }
        assert [stability.place(r, i)[1] for i in range(7)] == [
            "first",
            "inside",
            "inside",
            "bonus",
            "correction",
            "final",
            "ended",
        ]
        self.assertEqual(stability.place(dict(r, k=0), 1), (3, "single", 1))
        self.assertEqual(stability.place(r, 3), (1, "bonus", 3))

    def test_original_stage(self):
        for width in (8, 12, 15):
            opts, widths, frac = original.options(width)
            self.assertEqual(widths, sorted({width, 8, 0}, reverse=True))
            self.assertLess(frac, opts["gpu_memory_utilization"])
            spec = opts["speculative_config"]
            self.assertEqual(spec["rejection_sample_method"], "standard")
            self.assertEqual(spec["draft_sample_method"], "greedy")
            self.assertEqual(spec["method"], "ngram_gpu")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "head"
            stage_original.stage(path)
            self.assertEqual(
                {p.name for p in path.iterdir()},
                {
                    "engine.py",
                    "prompts.json",
                    "original.py",
                    "rake_align.py",
                    "run.sh",
                    "scope.sh",
                    "SHA256SUMS",
                },
            )
            self.assertNotIn("swift", (path / "run.sh").read_text())
            self.assertIn('VLLM_PLUGINS=""', (path / "run.sh").read_text())

    def test_long_stage(self):
        import runpy

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "wide"
            wide.stage(path)
            items = json.loads((path / "prompts.json").read_text())
            self.assertEqual(len(items), 65)
            self.assertTrue(
                all(
                    set(r) == {"prompt", "cap", "case", "group", "temperature", "seed"}
                    for r in items
                )
            )
            self.assertEqual(items[0]["group"], "edits")
            driver = runpy.run_path(str(path / "original.py"))
            self.assertEqual(driver["MAX_LEN"], wide.MAX_LEN)
            self.assertEqual(driver["GROUPS"], wide.GROUPS)
            for size in wide.RESOURCES:
                self.assertEqual(driver["arms"](size), wide.arms(size))
                opts, widths, frac = driver["options"](size)
                self.assertEqual(widths, [size, 15])
                self.assertEqual(opts["max_num_seqs"], 2)
                self.assertEqual(frac, wide.RESOURCES[size][1])
                self.assertEqual(
                    len(
                        list(original.lab.plan(items, wide.GROUPS, wide.arms(size), 2))
                    ),
                    128,
                )

    def test_console_inputs(self):
        import editor

        rows, _, _ = wide.transfer.load()
        records = deck.analyse.read(wide.transfer.DATA)
        for row, change, raw in zip(rows, wide.transfer.CHANGES, records, strict=True):
            lang = "Go" if raw["file"].endswith(".go") else "JavaScript"
            self.assertEqual(
                editor.prompt(raw["code"] + "\n", change[2], lang), row["prompt"]
            )
        self.assertEqual(
            editor.prompt(editor.EXAMPLE, editor.CHANGE, "Python"),
            deck.message(editor.EXAMPLE, editor.CHANGE),
        )

    def test_no_draft_control(self):
        row = {
            "number": 1,
            "case": "tiny",
            "arm": "single",
            "k": 0,
            "temperature": 0,
            "input_tokens": 2,
            "generated": 3,
            "counts": {},
            "chunks": [[1, 1], [2, 2], [3, 3]],
            "inserted": 0,
        }
        steps = head_results.check(row, ("single", 0), [9, 2])
        self.assertEqual(steps["steps"], 2)
        with self.assertRaises(AssertionError):
            head_results.check(
                dict(row, chunks=[[1, 1], [2, 3]]), ("single", 0), [9, 2]
            )
        with self.assertRaises(AssertionError):
            head_results.check(
                dict(row, counts={"draft_tokens": 8}), ("single", 0), [9, 2]
            )

    def test_many_prefixes(self):
        r = random.Random(213)
        for _ in range(120):
            base = r.choices(range(6), k=r.randint(1, 25))
            answer = r.choices(range(6), k=r.randint(1, 26))
            width = r.choice([1, 3, 8, 15])
            for kind in ("native", "prompt", "weighted"):
                self.assertEqual(
                    policy.simulate(base, answer, width, kind),
                    search(base, answer, width, kind),
                )

    def test_overlap_and_fallback(self):
        m = policy.Copier([2, 3, 2, 3, 5, 8])
        m.append([2, 3])
        self.assertEqual(m.propose(4, "native"), [5, 8, 2, 3])
        self.assertEqual(m.propose(4, "weighted"), [5, 8, 3, 3])
        m.append([6, 6])
        self.assertEqual(m.propose(3, "native"), [6, 6, 6])
        self.assertEqual(policy.simulate([0, 1], [10], 5, "native"), [1])
        with self.assertRaises(ValueError):
            policy.simulate([], [1], 2, "native")

    def test_inputs(self):
        items, ids, expected = deck.load()
        self.assertTrue(
            all(k in ids and k in expected for k in [r["case"] for r in items])
        )
        self.assertTrue(
            all(
                all(type(t) is int and 0 <= t < 248320 for t in group)
                for group in ids.values()
            )
        )
        planned = list(trial.lab.plan(items, trial.GROUPS, trial.ARMS, trial.REPEATS))
        self.assertEqual(len(planned), 192)
        for group in trial.GROUPS:
            orders = [q for r, q, _ in planned if r["group"] == group]
            for idx in range(4):
                for name in trial.ARMS:
                    self.assertEqual(sum(order[idx] == name for order in orders), 12)
        for r in items:
            by_arm = {}
            for item, order, _ in planned:
                if item == r:
                    for position, label in enumerate(order):
                        by_arm.setdefault(label, set()).add(position)
            self.assertEqual([len(by_arm[a]) for a in trial.ARMS], [2] * 4)

    def test_stage(self):
        with tempfile.TemporaryDirectory() as base:
            with_chat = Path(base) / "sample"
            stage_lookup.stage(with_chat, sampling=True)
            self.assertEqual(
                len(json.loads((with_chat / "writing.json").read_text())), 24
            )
            self.assertTrue((with_chat / "sampler_trial.py").is_file())
            path = Path(base) / "stage"
            stage_lookup.stage(path)
            self.assertFalse((path / "writing.json").exists())
            records = json.loads((path / "lookup.json").read_text())
            self.assertEqual(len(records), 96)
            self.assertTrue(
                all(
                    set(r) == {"case", "group", "prompt", "temperature", "cap", "seed"}
                    for r in records
                )
            )
            self.assertFalse((path / "tasks.json").exists())
            self.assertIn('/python" trial.py ', (path / "run.sh").read_text())
            manifests = set()
            for line in (path / "SHA256SUMS").read_text().splitlines():
                digest, f = line.split("  ", 1)
                manifests.add(f)
                self.assertEqual(
                    hashlib.sha256((path / f).read_bytes()).hexdigest(), digest
                )
            self.assertEqual(
                manifests,
                {
                    p.relative_to(path).as_posix()
                    for p in path.rglob("*")
                    if p.is_file() and p.name != "SHA256SUMS"
                },
            )
            with self.assertRaises(FileExistsError):
                stage_lookup.stage(path)


class Gate(unittest.TestCase):
    def setUp(self):
        self.engine = SimpleNamespace(has_unfinished_requests=lambda: False)
        self.bank = SimpleNamespace(
            options=["english"], apply=lambda name, ids: len(ids)
        )
        self.target = type("Target", (), {"propose": lambda self: "original"})()
        with patch.object(
            selector,
            "compatible",
            return_value=(self.target, {"native": lambda *a, **kw: "copy"}),
        ):
            self.switch = selector.Select(self.engine, self.bank)

    def test_safety(self):
        for k, temp in ((8, 0.1), (6, 0), (4, 0)):
            with self.assertRaises(ValueError), self.switch.choose("native", k, temp):
                self.fail("accepted invalid request")
        self.engine.has_unfinished_requests = lambda: True
        with self.assertRaises(RuntimeError), self.switch.choose("native", 8, 0):
            self.fail("accepted concurrent request")
        self.assertEqual(self.target.propose(), "original")

    def test_scope(self):
        with self.switch.choose("native", 8, 0):
            self.assertEqual(self.switch.apply("native", [3, 1]), 0)
            self.assertEqual(
                self.target.propose(
                    SimpleNamespace(num_reqs=1), num_speculative_tokens=8
                ),
                "copy",
            )
            with self.assertRaises(RuntimeError), self.switch.choose("native", 8, 0):
                self.fail("nested request")
        self.assertEqual(self.switch.calls, 1)
        with self.switch.choose("english+input", 8, 0):
            self.assertEqual(self.target.propose(), "original")
            self.assertEqual(self.switch.apply("english+input", [3, 1]), 2)
            self.assertEqual(self.switch.calls, 0)
        with self.assertRaises(RuntimeError), self.switch.choose("native", 8, 0):
            pass
        with self.assertRaises(RuntimeError), self.switch.choose("native", 8, 0):
            self.target.propose(SimpleNamespace(num_reqs=2), num_speculative_tokens=8)
        self.assertEqual(self.target.propose(), "original")
        self.assertIsNone(self.switch.mode)
