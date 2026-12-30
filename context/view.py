"""Render a self-contained offline view from the same rows as the paper."""

import argparse
import json
from pathlib import Path

import report


def render(out):
    data = {
        key: list(fn())
        for key, fn in [
            ("measurements", report.windows),
            ("paired", report.matched),
            ("summary", report.followup_summary),
            ("large", lambda: report.followup_summary("expanded")),
            ("chats", report.chats),
            ("copies", report.copies),
            ("quality", report.audits),
        ]
    }
    data["primary"] = "aligned"
    template = Path(__file__).with_name("view.template").read_text()
    encoded = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    if template.count("{{DATA}}") != 1:
        raise ValueError("Expected a single data block")
    out.write_text(template.replace("{{DATA}}", encoded))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, default=Path(__file__).with_name("explorer.html")
    )
    render(p.parse_args().out)
