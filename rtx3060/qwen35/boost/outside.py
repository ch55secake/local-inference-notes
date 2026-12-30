"""Exercise target tokens outside a restricted draft's vocabulary."""

import json
import re
import sys
from pathlib import Path

from messages import request
from prefill import query_http

EXAMPLES = [
    "お誕生日おめでとう！また明日。",
    "明天上午十点在图书馆见。",
    "Доброе утро, увидимся в пятницу!",
    "موعدنا غدًا في المكتبة.",
    "ನಾಳೆ ಭೇಟಿಯಾಗೋಣ.",
    "Cheesecake, crème brûlée, and a 🦔.",
    "def naïve_sum(items): return sum(items)",
    "GL_EXT_shader_explicit_arithmetic_types_float16",
]


def check(tag):
    if not re.fullmatch("[a-z0-9]+", tag):
        raise ValueError("Invalid run label")
    cfg = json.loads(Path(tag + ".local").read_text())
    with open(tag + ".outside", "x") as out:
        for i, text in enumerate(EXAMPLES):
            turns = [
                {
                    "role": "user",
                    "content": "Copy the next line exactly. Return only that line.\n"
                    + text,
                }
            ]
            row = request(cfg, turns, 0, 513 + i, 72)
            data = json.loads(
                query_http(
                    cfg,
                    "/tokenize",
                    {
                        "model": "bench",
                        "prompt": row["reply"],
                        "add_special_tokens": False,
                    },
                )
            )
            ids = data["tokens"]
            print(
                json.dumps({"expected": text, "ids": ids, **row}), file=out, flush=True
            )
            print(i + 1, text == row["reply"], max(ids), row["generated"])


if __name__ == "__main__":
    check(sys.argv[1])
