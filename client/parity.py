"""Generate the expected HTTP messages by running the archived Python interface with fake I/O."""

import argparse
import io
import json
import os
import runpy
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import export_chat

CASES = [
    [],
    ["--write"],
    ["--interactive", "--seed", "3"],
    ["--temperature", "0", "--drafts", "auto", "--gaps"],
    ["--drafts", "8", "--write", "--long"],
    ["--quick"],
    ["--quick", "--raw"],
    ["--quick", "--write"],
    ["--drafts", "2", "--no-wait"],
    ["--drafts", "4", "--max-tokens", "24"],
    ["--edit", "Change n to 9."],
    ["--edit", "Set n to 0", "--drafts", "8", "--temperature", "0.1"],
]
PROMPT = "  def size(n=8):\n    return n  # π < 5 & 4 > 2\n"
CFG = {
    "port": 12345,
    "key": "placeholder",
    "profile": "sprint4",
    "runtime": "/unused",
    "paths": ["draft"],
    "draft_lengths": [2, 4, 6, 8],
}


class Capture:
    def __init__(self, *args, **kw):
        pass

    def connect(self):
        pass

    def request(self, method, path, body, headers):
        assert method == "POST" and path == "/v1/chat/completions"
        self.seen.append(json.loads(body))

    def getresponse(self):
        f = io.BytesIO(
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n'
        )
        f.status = 200
        return f

    def close(self):
        pass


def cases(root):
    export_chat.export(root / "client.zip")
    with ZipFile(root / "client.zip") as archive:
        for name in ["ask9.py", "ready9.py"]:
            (root / name).write_bytes(archive.read("qwen35/stride/" + name))
    (root / "dummy.local").write_text(json.dumps(CFG))
    (root / "dummy.local").chmod(0o600)
    (root / "dummy.pid").write_text("314")
    sys.path.insert(0, str(root))
    import ready9

    for flags in CASES:
        text = PROMPT if "--edit" in flags else "   Explain <one> & two. π\n"
        Capture.seen = []
        with (
            patch.object(ready9, "wait", lambda *args: None),
            patch("http.client.HTTPConnection", Capture),
            patch("sys.argv", ["ask9.py", "dummy", *flags]),
            patch("sys.stdin", io.StringIO(text)),
            patch("sys.stderr", io.StringIO()),
            patch("sys.stdout", io.StringIO()),
        ):
            runpy.run_path(str(root / "ask9.py"), run_name="__main__")
        (body,) = Capture.seen
        yield {"flags": flags, "text": text, "body": body}


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "requests.json")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        payload = {"config": CFG, "cases": list(cases(Path(tmp)))}
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(len(CASES), "offline reference requests")
