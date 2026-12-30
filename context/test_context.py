"""Offline constraints on the client, cache hint and measurement plan."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import build
from dialog import Conversation, report, suffix_length
from holdout import plan
from junction import choose, register


class DialogTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.doc = self.dir / "doc"
        self.doc.write_text("一\n")

    def test_one_prefix_per_chat(self):
        chat = Conversation(self.doc, chat=True)
        turn = chat.messages("First?")
        self.assertEqual(turn, [{"role": "user", "content": "一\n\n\nFirst?"}])
        chat.commit(turn, "Yes")
        self.assertEqual(len(turn), 1)
        preview = chat.messages("An aborted request")
        self.assertEqual(len(preview), 3)
        second = chat.messages("Second?")
        self.assertEqual(
            [s["content"] for s in second], ["一\n\n\nFirst?", "Yes", "Second?"]
        )
        self.doc.write_text("Updated")
        chat.reset()
        self.assertEqual(chat.messages("First?"), turn)
        self.assertEqual(
            Conversation(self.doc).messages("Q")[0]["content"], "Updated\n\nQ"
        )

    def test_independent_requests(self):
        client = Conversation(self.doc)
        req = client.messages("Q")
        client.commit(req, "Answer")
        self.assertEqual(client.messages("Q"), req)
        self.assertEqual(
            Conversation().messages("Hi"), [{"role": "user", "content": "Hi"}]
        )
        self.doc.write_text("  \n  ")
        for path in (self.doc, self.dir, self.dir / "unavailable"):
            with self.assertRaises(ValueError):
                Conversation(path)
        self.doc.write_bytes(b"\xff")
        with self.assertRaises(UnicodeError):
            Conversation(self.doc)

    def test_accounting(self):
        usage = {
            "prompt_tokens": 1027,
            "completion_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": 832},
        }
        self.assertIn("832 reused", report(usage, 131072))
        self.assertIn("1,077 of 131,072", report(usage, 131072))
        usage["prompt_tokens_details"] = None
        self.assertNotIn("reused", report(usage, 131072))
        self.assertIn("did not report", report({}, 131072))

    @patch("http.client.HTTPConnection")
    def test_question_only_and_fallback(self, http):
        cfg = {"port": 1234, "key": "fixture"}
        conn = http.return_value
        reply = conn.getresponse.return_value
        reply.status = 200
        reply.read.return_value = b'{"count":23}'
        self.assertEqual(suffix_length(cfg, "Q"), 25)
        method, path, body, _ = conn.request.call_args.args
        self.assertEqual((method, path), ("POST", "/tokenize"))
        self.assertEqual(
            json.loads(body)["messages"], [{"role": "user", "content": "Q"}]
        )
        reply.status = 404
        self.assertIsNone(suffix_length(cfg, "Q"))
        reply.status = 200
        reply.read.return_value = b"Bad response"
        self.assertIsNone(suffix_length(cfg, "Q"))
        conn.request.side_effect = OSError()
        self.assertIsNone(suffix_length(cfg, "Q"))
        self.assertEqual(conn.close.call_count, 4)


class HintTests(unittest.TestCase):
    def test_boundary(self):
        for bad in (None, True, "1200", 2000, 0, -3, 0.5, 64):
            self.assertEqual(choose(2000, 576, 0, bad), 0)
        self.assertEqual(choose(2000, 576, 1024, 1199), 1152)
        self.assertEqual(choose(2000, 576, 1152, 1199), 0)
        self.assertEqual(choose(2000, 0, 0, 1344), 0)

    def test_scheduler_changes_only_a_missing_boundary(self):
        class Scheduler:
            mamba_shared_prefix_checkpoint = True
            connector = None
            block_size = 576
            hash_block_size = 64
            baseline = (object(), 123, 0, False)

            def _get_local_prefix_cache_hit(self, request, max_cache_hit_length=None):
                return self.baseline

        scheduler = Scheduler()
        fake = SimpleNamespace(Scheduler=Scheduler)
        config = {"rake_suffix": 130}
        req = SimpleNamespace(
            num_prompt_tokens=2060,
            num_computed_tokens=0,
            sampling_params=SimpleNamespace(extra_args=config),
        )
        with (
            patch("junction.version", return_value="0.36.0"),
            patch.dict(sys.modules, {"vllm.v1.core.sched.scheduler": fake}),
        ):
            register()
            installed = Scheduler._get_local_prefix_cache_hit
            register()
            self.assertIs(installed, Scheduler._get_local_prefix_cache_hit)

            def call():
                return scheduler._get_local_prefix_cache_hit(req)

            self.assertEqual(call(), (*scheduler.baseline[:2], 1728, False))
            for name, value in (
                ("connector", object()),
                ("mamba_shared_prefix_checkpoint", False),
                ("baseline", (None, 15, 787, False)),
                ("baseline", (None, 15, 0, True)),
                ("baseline", (None, 1800, 0, False)),
            ):
                with patch.object(scheduler, name, value):
                    self.assertIs(call(), scheduler.baseline)
            with patch.object(req, "num_computed_tokens", 1):
                self.assertIs(call(), scheduler.baseline)
            for n in (1, 12, None, 2060, 2200, "20", True, -1):
                config["rake_suffix"] = n
                self.assertIs(call(), scheduler.baseline)
        with (
            patch("junction.version", return_value="0.37.0"),
            self.assertRaises(RuntimeError),
        ):
            register()

    def test_holdout(self):
        cases = list(plan())
        self.assertEqual(len(cases), 12)
        self.assertEqual(sum(bool(order[0]) for *_, order in cases), 6)
        self.assertEqual(len({n for _, n, *_ in cases}), 12)


class ClientBuildTests(unittest.TestCase):
    def test_all_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, options in build.PROFILES.items():
                with self.subTest(name=name):
                    dest = Path(tmp) / name
                    build.build(dest, **options)
                    launch = (dest / "swift/launch.sh").read_text()
                    expected = (
                        "CUSTOM"
                        if options.get("expand")
                        else options.get("backend", "CUSTOM")
                    )
                    self.assertIn(f"--attention-backend {expected}", launch)
                    self.assertEqual(
                        "--prefix-match-unit" in launch, options.get("fine", True)
                    )
                    self.assertEqual(
                        "int8_per_token_head" in launch,
                        options.get("cache") == "int8_per_token_head",
                    )
                    self.assertIn(
                        f"--max-model-len {options.get('maximum', 131072)}",
                        (dest / "serve.sh").read_text(),
                    )
                    for f in dest.rglob("*.py"):
                        compile(f.read_bytes(), str(f), "exec")
                    launch_cmd = [sys.executable, "-SB", "ask9.py", "demo", "--help"]
                    self.assertIn(
                        "--context",
                        subprocess.check_output(launch_cmd, text=True, cwd=dest),
                    )
                    self.assertIn(
                        f"{options.get('maximum', 131072):,}",
                        (dest / "README.md").read_text(),
                    )

    def test_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "long"
            build.build(folder)
            with self.assertRaises(FileExistsError):
                build.build(folder)
            files = set()
            for line in (folder / "SHA256SUMS").read_text().splitlines():
                digest, name = line.split("  ", 1)
                files.add(name)
                f = folder / name
                self.assertFalse(f.is_symlink())
                self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(), digest)
                self.assertEqual(f.stat().st_mode & 0o077, 0)
                if f.suffix == ".sh":
                    subprocess.run(["bash", "-n", str(f)], check=True)
                elif f.suffix == ".py":
                    compile(f.read_bytes(), name, "exec")
            self.assertEqual(
                files | {"SHA256SUMS"},
                {
                    p.relative_to(folder).as_posix()
                    for p in folder.rglob("*")
                    if p.is_file()
                },
            )
            for item in (
                "--attention-backend CUSTOM",
                "--enable-prefix-caching",
                "--prefix-match-unit 64",
            ):
                self.assertIn(item, (folder / "swift/launch.sh").read_text())
            self.assertIn("--max-model-len 131072", (folder / "serve.sh").read_text())
            self.assertIn("context_window", (folder / "serve.sh").read_text())
            cli = [sys.executable, "-SB", "ask9.py", "test"]
            help_text = subprocess.check_output([*cli, "--help"], cwd=folder, text=True)
            for opt in (
                "--chat",
                "--context",
                "--gaps",
                "--drafts",
                "--interactive",
                "--edit",
            ):
                self.assertIn(opt, help_text)
            for args in (
                ["--chat", "--interactive"],
                ["--chat", "--edit", "fix"],
                ["--max-tokens", "131072"],
                ["--context", "missing"],
            ):
                proc = subprocess.run(
                    cli + args,
                    cwd=folder,
                    capture_output=True,
                    check=False,
                    text=True,
                    input="test",
                )
                self.assertEqual(proc.returncode, 2)
                self.assertIn("error:", proc.stderr)


if __name__ == "__main__":
    unittest.main()
