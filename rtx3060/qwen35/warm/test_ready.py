"""Offline regression checks for chat readiness, warmed modes and guardrails."""

import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from run import MODES
from test_profiles import INSTALL, params, switch

spec = importlib.util.spec_from_file_location("local_ready", INSTALL / "ready9.py")
ready = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ready)


class ReadyTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.base = Path(self.directory.name).resolve()
        self.runtime = self.base / f"qchat-{os.getuid()}.12abcXYZ"
        self.runtime.mkdir(mode=0o700)
        self.pid = os.getpid()
        self.config = {
            "runtime": str(self.runtime),
            "paths": list(ready.MODES),
            "port": 1,
        }
        self.path = self.base / "tmp.local"
        self.path.write_text(json.dumps(self.config))
        self.path.chmod(0o600)

    def test_requires_health_and_complete_warmup(self):
        with (
            patch.object(ready, "matching", return_value=True),
            patch.object(ready, "health", return_value=True),
            patch.object(ready.os, "getppid", return_value=self.pid),
        ):
            self.assertEqual(ready.phase(self.config, self.pid)["phase"], "loading")
            with self.assertRaises(TimeoutError):
                ready.wait(self.base, "tmp", self.config, self.pid, 0)
            seen = []

            def probe(cfg, mode):
                state = ready.phase(cfg, self.pid)
                self.assertEqual(state["phase"], "warming")
                self.assertEqual(state["mode"], mode)
                self.assertEqual(len(state["probes"]), len(seen))
                seen.append(mode)
                return {"mode": mode, "tokens": 12, "elapsed_ms": 90.0}

            with (
                patch.object(ready, "warm", side_effect=probe),
                redirect_stdout(io.StringIO()),
            ):
                ready.prepare(self.base, "tmp", self.pid)
            self.assertEqual(tuple(seen), ready.MODES)
            state = ready.wait(self.base, "tmp", self.config, self.pid, 0)
            self.assertEqual(state["phase"], "ready")
            self.assertEqual(len(list(self.runtime.iterdir())), 1)
            self.assertNotIn("key", state)
            with self.assertRaises(RuntimeError):
                ready.wait(self.base, "tmp", self.config, self.pid + 1, 0)

    def test_failed_probe_never_publishes_ready(self):
        with (
            patch.object(ready, "matching", return_value=True),
            patch.object(ready, "health", return_value=True),
            patch.object(ready.os, "getppid", return_value=self.pid),
            patch.object(ready, "warm", side_effect=RuntimeError("private token")),
        ):
            with redirect_stderr(io.StringIO()):
                ready.prepare(self.base, "tmp", self.pid)
            with self.assertRaisesRegex(RuntimeError, "warmup failed"):
                ready.wait(self.base, "tmp", self.config, self.pid, 0)
        data = ready.state_path(self.config).read_text()
        self.assertNotIn("private token", data)
        self.assertEqual(json.loads(data)["phase"], "failed")

    def test_runtime_ownership(self):
        self.runtime.chmod(0o755)
        with self.assertRaises(PermissionError):
            ready.state_path(self.config)
        cfg = {**self.config, "runtime": str(self.base)}
        with self.assertRaises(ValueError):
            ready.state_path(cfg)
        self.assertFalse(ready.matching(self.base, "tmp", self.pid, 1))

    def test_exact_sampling_parameters_and_refusal_of_unsupported_combinations(self):
        for name, key in [
            ("quick", "v"),
            ("normal", "b"),
            ("greedy", "g"),
            ("write", "i"),
            ("draft", "j"),
            ("raw", "q"),
        ]:
            quick, _, opts = MODES[key]
            settings = ready.options(name)
            self.assertEqual(
                settings.pop("vllm_xargs", None), {"rake_quick": 1} if quick else None
            )
            self.assertEqual(settings, opts or {})
            self.assertEqual(
                switch.eligible(
                    params(extra_args={"rake_quick": 1} if quick else None, **settings)
                ),
                quick,
            )
        self.assertEqual(ready.options("quick", legacy=True), ready.options("raw"))
        for settings in [
            {"top_k": 20},
            {"top_k": 20, "top_p": 0.8},
            {"repetition_penalty": 1.08},
            {"frequency_penalty": 1},
        ]:
            self.assertFalse(switch.eligible(params(**settings)))
        with self.assertRaises(ValueError):
            ready.options("bogus")

    def test_faulty_stream(self):
        class Response:
            status = 200

            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"Hi"}}],"usage":{"completion_tokens":1}}\n'

        with patch.object(ready.http.client, "HTTPConnection") as mock:
            mock.return_value.getresponse.return_value = Response()
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                ready.warm({"key": "test", "port": 1}, "quick")
            mock.return_value.close.assert_called_once()

    def test_io_pressure_snapshot(self):
        spec = importlib.util.spec_from_file_location("status", INSTALL / "status9.py")
        status = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"ready9": ready}):
            spec.loader.exec_module(status)
        record = self.base / "io.pressure"
        output = io.StringIO()
        with redirect_stdout(output):
            status.show_io(self.base)
            record.write_text("some avg60=2.6 total=999\n")
            status.show_io(self.base)
            self.assertEqual(output.getvalue(), "")
            record.write_text(
                "some avg10=41.24 avg60=1.4 avg300=5 total=42712345\nfull avg10=0.00 total=19\n"
            )
            status.show_io(self.base)
        self.assertIn("42.71 s", output.getvalue())
        self.assertIn("41.2%", output.getvalue())

    def test_legacy(self):
        with (
            patch.object(ready, "matching", return_value=True),
            patch.object(ready, "health", return_value=True),
        ):
            self.assertEqual(
                ready.wait(self.base, "tmp", {"port": 1}, self.pid, 0)["phase"],
                "legacy",
            )
        with (
            patch.object(ready, "matching", return_value=False),
            self.assertRaises(RuntimeError),
        ):
            ready.wait(self.base, "tmp", {"port": 1}, self.pid, 0)

    def test_no_ambiguous_flags(self):
        for flags in [
            ["--raw"],
            ["--quick", "--raw", "--write"],
            ["--max-tokens", "4096"],
            ["--long", "--max-tokens", "250"],
            ["--temperature", "0", "--write"],
        ]:
            p = subprocess.run(
                [sys.executable, "-SB", str(INSTALL / "ask9.py"), "tmp", *flags],
                input="abc",
                capture_output=True,
                check=False,
                text=True,
                timeout=5,
            )
            self.assertEqual(p.returncode, 2)

    def test_selection_index(self):
        ids = json.loads((INSTALL / "swift/rake_swift/freq.json").read_text())["ids"]
        original = json.loads((INSTALL.parent / "pilots/freq.json").read_text())["ids"]
        self.assertEqual(ids, original[: len(ids)])
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(0, len(ids) % 256)
        self.assertGreaterEqual(min(ids), 0)
        self.assertLess(max(ids), 248032)


if __name__ == "__main__":
    unittest.main()
