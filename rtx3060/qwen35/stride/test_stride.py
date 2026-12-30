"""Offline checks for the one-server experiment. No CUDA dependency."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import addon
import audit
import stage
import viewer
import window
from analyse import aggregate, group_pairs, paired_gain, validate
from frontier import BASE, stats


class SchedulerTests(unittest.TestCase):
    def owner(self, k):
        return NS(
            num_spec_tokens=4,
            dynamic_sd_lookup=[0, 4, 3, 2, 2],
            requests={"r": NS(sampling_params=NS(extra_args={"rake_steps": k}))},
        )

    def batch(self):
        return NS(
            num_scheduled_tokens={"r": 5},
            skip_drafts=False,
            scheduled_spec_decode_tokens={"r": [1, 2, 3, 4]},
            num_spec_tokens_to_schedule=4,
        )

    def test_count_changes_only_next_step(self):
        for k in (2, 3, 4):
            b = self.batch()
            window.select(self.owner(k), b)
            self.assertEqual(b.num_spec_tokens_to_schedule, k)
            self.assertEqual(b.scheduled_spec_decode_tokens, {"r": [1, 2, 3, 4]})
            self.assertEqual(b.num_scheduled_tokens, {"r": 5})

    def test_skip_and_invalid_and_multiple(self):
        for k in (None, "3", True, 3.0, 1, -2, 5, 0):
            b = self.batch()
            window.select(self.owner(k), b)
            self.assertEqual(b.num_spec_tokens_to_schedule, 4)
        b = self.batch()
        b.skip_drafts = True
        window.select(self.owner(2), b)
        self.assertEqual(b.num_spec_tokens_to_schedule, 4)
        b.skip_drafts = False
        b.num_scheduled_tokens["other"] = 1
        b.num_spec_tokens_to_schedule = 3
        window.select(self.owner(2), b)
        self.assertEqual(b.num_spec_tokens_to_schedule, 3)

    def test_unknown_graph_layout(self):
        o = self.owner(2)
        o.dynamic_sd_lookup = None
        with self.assertRaises(RuntimeError):
            window.select(o, self.batch())

    def test_longer_default_and_choices(self):
        for k, expected in (
            (None, 4),
            ("6", 4),
            (3, 4),
            (2, 2),
            (8, 8),
            (6, 6),
            (4, 4),
        ):
            owner = self.owner(k)
            owner.num_spec_tokens = 8
            owner.dynamic_sd_lookup = [0, 8, 6, 4, 2]
            batch = self.batch()
            batch.num_spec_tokens_to_schedule = 8
            window.select(owner, batch)
            self.assertEqual(batch.num_spec_tokens_to_schedule, expected)
        owner.requests["r"].sampling_params.extra_args = {
            "rake_steps": 8,
            "rake_quick": 1,
        }
        batch.num_spec_tokens_to_schedule = 8
        window.select(owner, batch)
        self.assertEqual(batch.num_spec_tokens_to_schedule, 4)

    def test_auto_tracks_accepted_early_drafts(self):
        owner = self.owner(-1)
        owner.num_spec_tokens = 8
        owner.dynamic_sd_lookup = [0, 8, 6, 4, 2]
        req = owner.requests["r"]
        req.sampling_params.temperature = 0.0
        req.num_output_tokens = 0

        def advance(count):
            req.num_output_tokens += count
            b = self.batch()
            b.num_spec_tokens_to_schedule = 8
            window.select(owner, b)
            return b.num_spec_tokens_to_schedule

        self.assertEqual(advance(0), 4)
        self.assertEqual(advance(1), 4)
        for _ in range(7):
            self.assertEqual(advance(3), 4)
        self.assertEqual(advance(4), 8)
        self.assertEqual(advance(0), 8)
        values = [advance(1) for _ in range(40)]
        self.assertIn(6, values)
        self.assertIn(4, values)
        self.assertEqual(values[-1], 2)
        self.assertEqual(len(req._rake_history[1]), 32)
        self.assertEqual(advance(20), 4)

    def test_install_once(self):
        class Fake:
            def _update_after_schedule(self, scheduler_output):
                return scheduler_output.num_spec_tokens_to_schedule

        with (
            patch.dict(
                sys.modules, {"vllm.v1.core.sched.scheduler": NS(Scheduler=Fake)}
            ),
            patch.object(window, "version", return_value="0.36.0"),
        ):
            window.register()
            update = Fake._update_after_schedule
            window.register()
            self.assertIs(Fake._update_after_schedule, update)
            self.assertEqual(update(self.owner(3), self.batch()), 3)
        with (
            patch.object(window, "version", return_value="different"),
            self.assertRaises(RuntimeError),
        ):
            window.register()


class StatsTests(unittest.TestCase):
    def setUp(self):
        self.data = [
            dict(r, k=0, rep=0, expected=None)
            for r in map(json.loads, (BASE / "wsstrict.jsonl").read_text().splitlines())
            if r["mode"] == "b"
        ]

    def test_old_speed(self):
        for r in self.data:
            validate(r)
        self.assertAlmostEqual(aggregate(self.data)["tps"], 199.082, places=3)
        self.assertEqual(len(group_pairs(self.data)), 18)

    def test_frontier(self):
        tbl = {(r["suite"], r["mode"]): r for r in stats(BASE)}
        self.assertEqual(tbl["code", "b"]["steps"], 344)
        self.assertAlmostEqual(tbl["code", "b"]["p4"], 129 / 344)
        self.assertAlmostEqual(tbl["story", "b"]["p4"], 25 / 384)
        self.assertAlmostEqual(tbl["wsfive", "b"]["breakeven_k3_ms"], 0.54653, places=4)

    def test_wrong_counts_invalid(self):
        r = copy.deepcopy(self.data[0])
        r["k"] = 3
        r["params"] = {"vllm_xargs": {"rake_steps": 3}}
        with self.assertRaises(ValueError):
            validate(r)
        r["k"] = 0
        r["params"] = None
        r["counts"]["accepted_tokens"] += 1
        with self.assertRaises(ValueError):
            validate(r)

    def test_auto_positions_are_paired(self):
        r = copy.deepcopy(self.data[0])
        r.update(k=-1, params={"vllm_xargs": {"rake_steps": -1}})
        validate(r)
        r["counts"]["verified_tokens_per_pos_2"] -= 1
        with self.assertRaises(ValueError):
            validate(r)

    def test_incomplete_pairs(self):
        with self.assertRaises(ValueError):
            group_pairs(self.data + [dict(self.data[0], k=3)])
        with self.assertRaises(ValueError):
            group_pairs(self.data + [self.data[0]])
        with self.assertRaises(ValueError):
            group_pairs(self.data + [dict(self.data[0], seed=2222, k=3)])

    def test_clustered_gain(self):
        a = self.data + [dict(x, rep=1) for x in self.data]
        b = [dict(x, e2e_ms=x["e2e_ms"] / 2) for x in a]
        for result in paired_gain(a, b, 100):
            self.assertAlmostEqual(result, 100)
        with self.assertRaises(ValueError):
            paired_gain(a, b[::-1])


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(r, k=0, rep=0, ordinal=0, expected=None, max_copy=r["repeats"])
            for r in map(json.loads, (BASE / "wsfix.jsonl").read_text().splitlines())
        ]
        self.plan = audit.planned("sweep", "0", True)

    def test_order_and_completeness(self):
        audit.check_complete(self.rows, self.plan)
        for incomplete in (self.rows[:-1], self.rows[::-1]):
            with self.assertRaises(ValueError):
                audit.check_complete(incomplete, self.plan)
        self.rows[0]["counts"]["verified_tokens_per_pos_0"] -= 1
        with self.assertRaises(ValueError):
            audit.check_complete(self.rows, self.plan)

    def test_template(self):
        self.rows[0]["reply"] += "</script><img src=x>"
        d = viewer.dataset("history", self.rows)
        html = viewer.render([d])
        self.assertNotIn("%DATA%", html)
        self.assertNotIn("<img src=x>", html)
        payload = html.split('id="payload">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(payload), [d])


class PlacementTests(unittest.TestCase):
    def test_exact_paired_changes(self):
        from position_report import test_pair

        self.assertEqual(test_pair(6, 0), 0.03125)
        self.assertEqual(test_pair(0, 6), 0.03125)
        self.assertEqual(test_pair(3, 1), 0.625)
        self.assertEqual(test_pair(0, 0), 1)

    def test_balanced_order(self):
        import collections
        import itertools

        import placement

        orders = placement.ORDERS
        self.assertEqual(len(orders), 4)
        self.assertTrue(all(set(x) == set(range(4)) for x in zip(*orders)))
        self.assertEqual(
            collections.Counter(
                pair for order in orders for pair in itertools.pairwise(order)
            ),
            collections.Counter(itertools.permutations(range(4), 2)),
        )

    def test_prompts(self):
        import ast

        import placement

        rows = placement.planned()
        self.assertEqual(len(rows), 192)
        seen = set()
        for i in range(0, len(rows), 4):
            batch = rows[i : i + 4]
            g = {(r["suite"].split("-")[-1], r["k"]): r for r in batch}
            self.assertEqual(set(g), set(placement.ARMS))
            a = g["first", 4]
            q, s = a["text"].split("\n\n", 1)
            self.assertNotIn(s, seen)
            seen.add(s)
            self.assertNotEqual(s, a["expected"])
            if a["suite"] == "placement-first":
                ast.parse(s)
                ast.parse(a["expected"])
            for k in (4, 6):
                self.assertEqual(g["first", k]["text"], q + "\n\n" + s)
                self.assertEqual(g["last", k]["text"], s + "\n\n" + q)
            self.assertEqual(
                len(
                    {
                        (r["seed"], r["temperature"], r["cap"], r["expected"])
                        for r in batch
                    }
                ),
                1,
            )


class StageTests(unittest.TestCase):
    def test_optional_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "client"
            addon.build(d)
            with self.assertRaises(FileExistsError):
                addon.build(d)
            for script in d.rglob("*.sh"):
                subprocess.run(["bash", "-n", str(script)], check=True)
            self.assertFalse((d / ".venv").exists())
            self.assertIn("1800 if args.wait else 0", (d / "status9.py").read_text())
            self.assertIn("0 if args.no_wait else 1800", (d / "ask9.py").read_text())
            self.assertFalse((d / "bench.py").exists())
            cmd = [sys.executable, "-SB", "ask9.py", "demo"]
            help_text = subprocess.check_output([*cmd, "--help"], cwd=d, text=True)
            self.assertIn("--drafts", help_text)
            self.assertIn("--edit", help_text)
            for flags in (
                ["--drafts", "3"],
                ["--drafts", "auto", "--quick"],
                ["--edit", "change x", "--write"],
                ["--edit", "x", "--quick"],
                ["--edit", "x", "--interactive"],
                ["--edit", "   "],
            ):
                bad = subprocess.run(
                    cmd + flags,
                    cwd=d,
                    capture_output=True,
                    check=False,
                    input="test",
                    text=True,
                )
                self.assertEqual(bad.returncode, 2)
            bad = subprocess.run(
                ["bash", "chat9.sh", "demo", "other"],
                cwd=d,
                capture_output=True,
                check=False,
            )
            self.assertEqual(bad.returncode, 2)
            self.assertIn(
                'data["draft_lengths"]=[2,4,6,8]', (d / "serve.sh").read_text()
            )
            self.assertIn('set -- "$1" sprint4', (d / "chat9.sh").read_text())

    def test_chat_launcher(self):
        import os
        import socket

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "stride"
            addon.build(dest)
            for name in [".venv", "engine-cache", "models", "headers"]:
                (root / name).mkdir()
            mock = root / "systemd-run"
            mock.write_text('#!/bin/bash\nset -eu\nprintf "%s\\n" "$@"\n')
            mock.chmod(0o700)
            with socket.socket(socket.AF_UNIX) as sock:
                sock.bind(str(root / "bus"))
                env = {
                    **os.environ,
                    "PATH": str(root) + os.pathsep + os.environ["PATH"],
                    "XDG_RUNTIME_DIR": str(root),
                }
                for _ in range(2):
                    test = subprocess.run(
                        ["bash", "chat9.sh", "demo"],
                        cwd=dest,
                        env=env,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    lines = test.stdout.splitlines()
                    self.assertEqual(
                        lines[-5:], ["--", "bash", "swift/launch.sh", "demo", "sprint4"]
                    )
                    self.assertIn("--user", lines)
                    self.assertIn("MemorySwapMax=0", lines)
                    self.assertEqual(
                        (dest / "models").resolve(), (root / "models").resolve()
                    )
            self.assertFalse((dest / "demo.pid").exists())

    def test_unseen_prompts_distinct(self):
        protocol = json.loads((stage.HERE / "protocol.json").read_text())
        initial = {
            r["text"]
            for n, v in protocol.items()
            if not n.startswith("x")
            for r in audit.planned(*v)
        }
        new = [
            r["text"]
            for n in ("xnew", "xfresh")
            for r in audit.planned(*protocol[n])
            if r["k"] == 4
        ]
        self.assertEqual(len(set(new)), 36)
        self.assertFalse(initial.intersection(new))

    def test_longer(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "s"
            stage.stage(dest, longer=True)
            script = (dest / "swift/launch.sh").read_text()
            self.assertIn('"num_speculative_tokens":8,', script)
            self.assertIn("[[1,1,8],[2,2,6],[3,3,4],[4,4,2]]", script)
            self.assertEqual(audit.planned("prime", "4a8", True)[1]["k"], -1)

    def test_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "p"
            stage.stage(d)
            with self.assertRaises(FileExistsError):
                stage.stage(d)
            for name in [
                "start.sh",
                "measure.sh",
                "swift/launch.sh",
                "serve.sh",
                "stop.sh",
            ]:
                subprocess.run(["bash", "-n", name], cwd=d, check=True)
            code = """from bench import generate
from collections import Counter
c=Counter((r['case'].split('-')[0],r['k'],r['ordinal']) for r in generate('contrast',[4,3,2],1,None,False))
assert len(c)==18 and set(c.values())=={4},c
assert len(list(generate('audit',[4],1,None,False)))==30
assert len(list(generate('edits',[4],1,None,False)))==12
assert len({r["text"] for r in generate("contrast",[4,3,2],1,None,False)})==24
assert all(r["expected"] and r["expected"] not in r["text"] for r in generate("edits",[4],1,None,False))
"""
            subprocess.run([sys.executable, "-SB", "-c", code], cwd=d, check=True)
            self.assertIn(
                "num_speculative_tokens_per_batch_size",
                (d / "swift/launch.sh").read_text(),
            )
            self.assertNotIn(
                "num_speculative_tokens_per_batch_size",
                (stage.BASE / "install/swift/launch.sh").read_text(),
            )


if __name__ == "__main__":
    unittest.main()
