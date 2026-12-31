"""Alternate full tokenization and reusable text across matched GPU histories."""

import argparse
import json
import random
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "context"))

import probe
import recall
from dialog import Conversation
from workload import SIZES, question, read_config, run_one, suffix_length

TRIAL = 611382


@contextmanager
def use_blocks(enabled=True):
    """Only the synchronous HTTP call needs a new chat-template option."""
    original = probe.request

    def submit(*args, params, **kw):
        changed = dict(params)
        changed["chat_template_kwargs"] = {
            "enable_thinking": False,
            "rake_cache_text": True,
        }
        return original(*args, params=changed, **kw)

    try:
        if enabled:
            probe.request = submit
        yield
    finally:
        probe.request = original


def schedule():
    for j, size in enumerate(SIZES):
        doc, keys = recall.archive(size, TRIAL)
        names = sorted(set(keys) - {"willow"})
        random.Random(f"ask-{TRIAL}-{size}").shuffle(names)
        for leg in range(2):
            chat = Conversation(chat=True)
            chat.prefix = doc
            for i, label in enumerate(["willow", *names]):
                kind = "load" if not i else "single" if i <= 8 else "chat"
                suffix = question(label).strip()
                turns = chat.messages(suffix)
                # Supply the same correct ticket to the following question in
                # both histories, even if the actual model answer was wrong.
                if kind == "chat":
                    chat.commit(turns, keys[label])
                use = i == 0 or (i + j + leg) % 2 == 0
                yield (
                    {
                        "case": f"{size}-{leg}-{label}",
                        "kind": kind,
                        "size": size,
                        "index": i,
                        "label": label,
                        "salt": f"file-text-{size}-{leg}",
                        "leg": leg,
                        "use_blocks": use,
                    },
                    turns,
                    suffix,
                    keys[label],
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Invalid run name")
    server = read_config(args.name)
    with args.out.open("x") as dest:
        for task, turns, suffix, answer in schedule():
            if len(turns) == 1:
                start = time.perf_counter()
                n = suffix_length(server[0], suffix)
                elapsed = 1000 * (time.perf_counter() - start)
                if not n:
                    raise RuntimeError("Missing suffix length")
                task.update(tail_tokens=n, hint_ms=round(elapsed, 4))
            with use_blocks(task["use_blocks"]):
                row = run_one(
                    server, task.pop("case"), turns, 751, 24, 0, answer, 4, **task
                )
            print(json.dumps(row, separators=(",", ":")), file=dest, flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--with-cache":
        import confirm
        import edits
        import rotation
        import source_trials
        import widths
        import workload

        sys.argv.pop(1)
        driver = {
            "main": workload.main,
            "confirm": confirm.main,
            "widths": widths.main,
            "source": source_trials.main,
            "rotation": rotation.main,
            "edits": edits.main,
            "cold": edits.main,
        }[sys.argv.pop(1)]
        with use_blocks():
            driver()
    else:
        main()
