"""Exercise the actual stdin and streaming client without a GPU."""

import io
import json
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from test_ready import INSTALL, ready


class Stream:
    status = 200

    def __init__(self, answer):
        self.answer = answer

    def __iter__(self):
        for count, t in enumerate((self.answer, "."), 1):
            event = {
                "choices": [
                    {
                        "delta": {"content": t},
                        "finish_reason": None if count == 1 else "stop",
                    }
                ],
                "usage": {"completion_tokens": count},
            }
            yield b"data: " + json.dumps(event).encode() + b"\n"
        yield b"data: [DONE]\n"


class ClientTests(unittest.TestCase):
    def simulate(self, stdin, flags):
        sent = []
        result = io.StringIO()
        notes = io.StringIO()

        class Handler:
            def __init__(self, host, port, timeout):
                self.address = host, port

            def connect(self):
                assert self.address == ("127.0.0.1", 7)

            def close(self):
                pass

            def request(self, method, path, body, headers):
                assert method == "POST" and path == "/v1/chat/completions"
                assert headers["Authorization"] == "Bearer dummy"
                self.params = json.loads(body)
                sent.append(self.params)

            def getresponse(self):
                return Stream(self.params["messages"][0]["content"])

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            client = root / "ask9.py"
            client.write_bytes((INSTALL / "ask9.py").read_bytes())
            ep = root / "a.local"
            ep.write_text(
                json.dumps(
                    {
                        "port": 7,
                        "key": "dummy",
                        "profile": "sprint4",
                        "runtime": str(root),
                        "paths": ready.MODES,
                    }
                )
            )
            ep.chmod(0o600)
            (root / "a.pid").write_text("34567")
            with (
                patch.dict(sys.modules, {"ready9": ready}),
                patch.object(sys, "argv", [str(client), "a", *flags]),
                patch.object(sys, "stdin", io.StringIO(stdin)),
                redirect_stdout(result),
                redirect_stderr(notes),
                patch.object(ready, "wait", return_value={"phase": "ready"}) as waited,
                patch.object(ready.http.client, "HTTPConnection", Handler),
            ):
                runpy.run_path(str(client), run_name="__main__")
                self.assertGreaterEqual(waited.call_count, len(sent))
        return sent, result.getvalue(), notes.getvalue()

    def test_separate_lines(self):
        requests, output, notes = self.simulate(
            "first\n  \nsecond prompt\n", ["--interactive", "--quick", "--gaps"]
        )
        self.assertEqual(output, "first.\nsecond prompt.\n")
        self.assertEqual(len(requests), 2)
        self.assertEqual(notes.count("finish stop"), 2)
        self.assertEqual(notes.count("Text gaps"), 2)
        self.assertNotIn("dummy", notes)
        for x, expected in zip(requests, ["first", "second prompt"]):
            self.assertEqual(x["messages"], [{"role": "user", "content": expected}])
            self.assertEqual(x["repetition_penalty"], 1.08)
            self.assertEqual(x["top_k"], 20)
            self.assertEqual(x["vllm_xargs"], {"rake_quick": 1})

    def test_multiline_unchanged(self):
        rows, result, _ = self.simulate("first\nsecond\n", ["--long", "--write"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(result, "first\nsecond.\n")
        self.assertEqual(rows[0]["max_tokens"], 3584)
        self.assertEqual(rows[0]["top_p"], 0.8)
        self.assertNotIn("vllm_xargs", rows[0])

    def test_raw_and_regular(self):
        for flags in ([], ["--quick", "--raw"]):
            rows, _, _ = self.simulate("first", flags)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["max_tokens"], 1536)
            self.assertNotIn("top_k", rows[0])
            self.assertEqual(bool(flags), "vllm_xargs" in rows[0])
            self.assertEqual(rows[0]["top_p"], 1.0)


if __name__ == "__main__":
    unittest.main()
