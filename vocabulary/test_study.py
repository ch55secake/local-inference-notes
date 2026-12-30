"""Offline contract tests. Run from the vocabulary directory."""

import ast
import io
import json
import subprocess
import unittest
from functools import lru_cache
from itertools import pairwise, product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import analyse
import bank
import engine
import proof
import screen
import stage
import terminal


def exhaustive(tokens, k):
    @lru_cache
    def optimal(i):
        if i >= len(tokens):
            return 0
        return 1 + min(
            optimal(j)
            for j in range(i + 1, min(i + k + 1, len(tokens)) + 1)
            if all(tokens[i : j - 1])
        )

    return optimal(1)


class DraftChecks(unittest.TestCase):
    def test_bound_by_dynamic_program(self):
        for n in range(1, 10):
            for tokens in product((0, 1), repeat=n):
                for k in (1, 2, 4, 6):
                    self.assertEqual(
                        screen.min_blocks(tokens, {1}, k), exhaustive(tokens, k)
                    )

    def test_last_miss_is_free(self):
        self.assertEqual(screen.min_blocks([9, 1, 1, 1, 1, 0, 1], {1}), 2)
        self.assertEqual(screen.min_blocks([0, 0, 0, 0, 0, 0], {1}), 5)
        self.assertEqual(screen.min_blocks([0, bank.TAIL, 1, 5], {1}), 1)

    def test_raw_bound(self):
        prompts = proof.inputs(list(stage.prompts()))
        self.assertEqual(len(prompts), 192)
        good = {
            "case": "unit",
            "k": 2,
            "ids": [7, 2, 3, 2, 2, 1],
            "chunks": [[0, 1], [1, 3], [2, 6]],
            "counts": {"drafts": 2},
        }
        data = proof.audit(good, {2})
        self.assertEqual((data["short"], data["short_missing"]), (1, 1))
        self.assertEqual(data["missing"], 3)
        with self.assertRaises(AssertionError):
            proof.audit(good, {1})
        with self.assertRaises(AssertionError):
            proof.audit(dict(good, chunks=[[0, 1], [1, 6]]), {2})

    def test_slots_unique(self):
        h, r = bank.split(list(range(512)))
        self.assertEqual(len(h), len(r))
        for prompt in [
            [],
            [1] * 100,
            [7, 260, 700, 701, 702, 701],
            list(range(1200)),
            list(range(1199, 260, -1)),
        ]:
            got = bank.additions(set(h), r, prompt)
            self.assertEqual(len(got), 256)
            self.assertEqual(len(set(h + got)), 512)
            if len(set(prompt) - set(h)) <= 256:
                self.assertLessEqual(set(prompt), set(h + got))

    def test_untrusted_ids(self):
        self.assertEqual(
            bank.additions(set(), [1, 2, 3], [None, False, True, bank.TAIL, -1, 1.0]),
            [1, 2, 3],
        )
        self.assertEqual(bank.additions(set(), [1, 2], [7, 4, 6, 4, 6]), [4, 6])
        for bad in (
            [2] * 256,
            list(range(511)),
            list(range(255)) + [bank.TAIL],
            list(range(255)) + [-1],
        ):
            with self.assertRaises(ValueError):
                bank.split(bad)

    def test_protocol(self):
        prompts = list(stage.prompts())
        self.assertEqual(len(prompts), 192)
        self.assertEqual(len({p["case"] for p in prompts}), len(prompts))
        old = {p["prompt"] for p in prompts if not p["group"].startswith("new-")}
        new = {p["prompt"] for p in prompts if p["group"].startswith("new-")}
        self.assertFalse(old & new)
        self.assertEqual(len(new), 60)
        sources = {
            x[2].strip()
            for name in ("patches", "updates", "placement")
            for x in json.loads(
                (screen.ARCHIVE / "stride" / (name + ".json")).read_text()
            )
        }
        selected = [item for item in prompts if item["group"] == "new-edits"]
        self.assertEqual(len(selected), 24)
        for item in selected:
            source = item["prompt"].rsplit("\n\n", 1)[0]
            instruction = (
                item["prompt"].rsplit("\n\n", 1)[1].removesuffix(terminal.SUFFIX)
            )
            self.assertEqual(terminal.message(source, instruction), item["prompt"])
            self.assertNotIn(source, sources)
            node = ast.parse(source)
            result = analyse.target(item)
            self.assertNotEqual(result, source)
            self.assertEqual(ast.parse(result).body[0].name, node.body[0].name)
            self.assertIn(source, (stage.ROOT / item["source"]).read_text())

    def test_even_orders(self):
        sched = engine.ordering(list(range(4)))
        self.assertEqual(len({tuple(r[k] for r in sched) for k in range(4)}), 4)
        for j in range(4):
            self.assertEqual({r[j] for r in sched}, set(range(4)))
        self.assertEqual(len({pair for r in sched for pair in pairwise(r)}), 12)

    def test_terminal(self):
        source = io.StringIO(
            "Hello\n:code abc\n:edit change it\npass\n:cancel\n"
            ":edit return 1\ndef size():\n    pass\n:end\n:quit\nIgnore\n"
        )
        with patch.object(terminal.sys, "stderr", new=io.StringIO()):
            self.assertEqual(
                list(terminal.prompts(source, True)),
                [
                    ("chat", "Hello\n", None),
                    ("code", "abc\n", None),
                    ("edit", "def size():\n    pass\n", "return 1"),
                ],
            )
        with self.assertRaises(terminal.InputError):
            terminal.message(" ", None)
        with self.assertRaises(terminal.InputError):
            terminal.message("def size(): pass", " ")
        out = io.StringIO()
        terminal.delivery("hello\u001b[2J\n\t \u009d", out)
        self.assertEqual(out.getvalue(), "hello[2J\n\t ")

    def test_terminal_request(self):
        cfg = SimpleNamespace(model_config=SimpleNamespace(max_model_len=128))
        engine_ = SimpleNamespace(vllm_config=cfg, get_tokenizer=lambda: None)
        bank_ = SimpleNamespace(options={"english": None})

        def mock(host, mem, number, row, arm, steps, emit):
            self.assertIs(host, engine_)
            self.assertIs(mem, bank_)
            self.assertTrue(row["prompt"].endswith(terminal.SUFFIX))
            self.assertEqual((row["cap"], arm, steps), (87, "english+input", 8))
            self.assertEqual(number, 3)
            emit("return ")
            emit("12")
            return {
                "visible_chunks_ms": [1, 2],
                "generated": 3,
                "arm": arm,
                "k": steps,
                "finish": "stop",
            }

        with (
            patch.object(engine, "measure", mock),
            patch.object(engine, "render", lambda *_: list(range(32))),
        ):
            out = io.StringIO()
            r = terminal.request(
                engine_, bank_, 3, out, "edit", "return 8", "change 8 to 12"
            )
            self.assertEqual(out.getvalue(), "return 12")
            self.assertIn("finish stop", terminal.timing(r))
        with (
            patch.object(engine, "render", lambda *_: list(range(128))),
            self.assertRaises(terminal.InputError),
        ):
            terminal.request(engine_, bank_, 3, io.StringIO(), "chat", "abc")

    def test_width_choice(self):
        arms = ["english", "english+input"]
        options = ["english@4", "english@6", "english+input@6", "english+input@8"]
        self.assertEqual(engine.settings(options, arms, 4), [8, 6, 4])
        for invalid in [[], ["english@4", "english"], ["output"], ["english@5"]]:
            with self.assertRaises(ValueError):
                engine.settings(invalid, arms, 4)
        params = SimpleNamespace(extra_args={"study_width": 6})
        req = SimpleNamespace(sampling_params=params)
        lookup = [0, 8, 6, 4]
        obj = SimpleNamespace(
            num_spec_tokens=8, dynamic_sd_lookup=lookup, requests={"q": req}
        )
        for key in [6, 8, 4, 2, 0, True, None, "6"]:
            params.extra_args["study_width"] = key
            batch = SimpleNamespace(
                num_scheduled_tokens={"q": 1},
                skip_drafts=False,
                num_spec_tokens_to_schedule=8,
            )
            if key in (4, 6, 8):
                engine.choose_width(obj, batch, lookup)
                self.assertEqual(batch.num_spec_tokens_to_schedule, key)
            else:
                with self.assertRaises(RuntimeError):
                    engine.choose_width(obj, batch, lookup)
        batch.skip_drafts = True
        engine.choose_width(obj, batch, lookup)
        self.assertEqual(batch.num_spec_tokens_to_schedule, 8)
        batch.skip_drafts = False
        batch.num_scheduled_tokens["r"] = 1
        params.extra_args["study_width"] = 4
        with self.assertRaises(RuntimeError):
            engine.choose_width(obj, batch, lookup)

    def test_single_list(self):
        with TemporaryDirectory() as tmp:
            for name in ["output", "english"]:
                dest = Path(tmp) / name
                stage.stage(dest, 40960, name)
                lists = json.loads((dest / "swift/rake_swift/orders.json").read_text())
                self.assertEqual(list(lists), [name])
                self.assertEqual(lists[name], stage.orders(40960)[name])
            with self.assertRaises(ValueError):
                stage.stage(Path(tmp) / "bad", 4096, "output")

    def test_resource_gate(self):
        gate = (
            (stage.HERE / "scope.sh")
            .read_text()
            .split("awk -F ',[[:space:]]*' '", 1)[1]
            .split("'; then", 1)[0]
        )
        for line, accept in [
            ("5394, 0, 52.06", True),
            ("5350, 3, 62", True),
            ("5394, 0, 62.01", False),
            ("5300, 0, 29", False),
            ("5394, 4, 50", False),
            ("5394, 0, N/A", False),
            ("5394, 0, 26.00\n5394, 0, 26.00", False),
            ("", False),
        ]:
            p = subprocess.run(
                ["awk", "-F", ",[[:space:]]*", gate],
                check=False,
                input=line + "\n",
                text=True,
            )
            self.assertEqual(p.returncode == 0, accept, line)

    def test_fit(self):
        items = screen.records()
        self.assertEqual(
            sum(len(x["reply"]) for x in items if x["group"] != "fit"), 35914
        )
        with self.assertRaises(AssertionError):
            screen.ranking(*screen.templates(), items)

    def test_stage(self):
        with TemporaryDirectory() as tmp:
            for width in (40960, 4096, 512):
                dest = Path(tmp) / str(width)
                stage.stage(dest, width)
                for py in dest.rglob("*.py"):
                    ast.parse(py.read_text())
                for sh in dest.glob("*.sh"):
                    subprocess.run(["bash", "-n", str(sh)], check=True)
                for order in json.loads(
                    (dest / "swift/rake_swift/orders.json").read_text()
                ).values():
                    bank.split(order)
                    self.assertEqual(len(order), width)
                self.assertFalse(
                    any(
                        p.is_symlink() or p.suffix in (".local", ".safetensors")
                        for p in dest.rglob("*")
                    )
                )
                with self.assertRaises(FileExistsError):
                    stage.stage(dest, width)

    def test_results(self):
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            analyse.analyse(t)
            for fn in ("summary.csv", "paired.csv"):
                self.assertEqual((t / fn).read_bytes(), (stage.HERE / fn).read_bytes())


if __name__ == "__main__":
    unittest.main()
