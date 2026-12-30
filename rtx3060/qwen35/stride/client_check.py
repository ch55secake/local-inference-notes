"""Compare the actual command-line client to the HTTP traces on the same server."""

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = (
    ("xpatches", 4, None),
    ("xpatches", 6, "6"),
    ("xpatches", 8, "8"),
    ("xstories", 2, "2"),
    ("xnew", -1, "auto"),
    ("xpatches", 4, "4"),
    ("xpatches", 4, None),
)


def source(root, run, k):
    rows = map(json.loads, (root / (run + ".jsonl")).read_text().splitlines())
    return next(r for r in rows if r["k"] == k and r.get("correct", True))


def sequence(root, edits):
    if edits:
        from options import EDIT_SUFFIX

        records = [
            x
            for x in map(json.loads, (root / "position.trace").read_text().splitlines())
            if x["suite"].startswith("placement-")
        ]
        if len(records) != 96:
            raise ValueError("Missing confirmation data")
        for i in range(24):
            selected = records[4 * i : 4 * i + 4]
            for k in (4, 6) if i % 2 == 0 else (6, 4):
                name = "placement-first" if k == 4 else "placement-last"
                x = next(r for r in selected if r["suite"] == name and r["k"] == k)
                if k == 4:
                    yield (
                        name,
                        k,
                        None,
                        x,
                        x["prompt"],
                        ["--temperature", "0", "--max-tokens", "768"],
                    )
                else:
                    code, instruction = x["prompt"].rsplit("\n\n", 1)
                    if not instruction.endswith(EDIT_SUFFIX):
                        raise ValueError("Missing instruction")
                    yield (
                        name,
                        k,
                        "edit",
                        x,
                        code + "\n",
                        ["--edit", instruction.removesuffix(EDIT_SUFFIX)],
                    )
    else:
        for name, k, arg in CASES:
            x = source(root, name, k)
            flags = ["--temperature", "0", "--max-tokens", str(x["limit"])]
            if arg is not None:
                flags += ["--drafts", arg]
            yield name, k, arg, x, x["prompt"], flags


def live(edits=False):
    from sample import counters
    from track import active, read_config

    cfg = read_config("look")[0]
    trace = "edits-cli.trace" if edits else "client.trace"
    with (HERE / trace).open("x") as out:
        for name, k, arg, x, text, flags in sequence(HERE, edits):
            command = [
                sys.executable,
                "-SB",
                "ask9.py",
                "look",
                "--seed",
                str(x["seed"]),
                "--gaps",
                *flags,
            ]
            if active(cfg):
                raise RuntimeError("Server busy")
            before = counters(cfg)
            start = time.perf_counter()
            z = subprocess.run(
                command,
                input=text,
                text=True,
                capture_output=True,
                timeout=120,
                check=True,
            )
            end = time.perf_counter()
            counts = {key: value - before[key] for key, value in counters(cfg).items()}
            if not z.stdout.endswith("\n"):
                raise ValueError("Incomplete text")
            row = {
                "run": name,
                "k": k,
                "case": x["case"],
                "option": arg,
                "answer": z.stdout[:-1],
                "start": start,
                "end": end,
                "metrics": z.stderr,
                "counts": counts,
            }
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
            print(
                k,
                "same",
                row["answer"] == x["reply"],
                z.stderr.split("ms to first text")[0].splitlines()[-1],
                "ms",
                flush=True,
            )


def offline(edits=False):
    from analyse import write

    root = HERE / "data"
    trace = "edits-cli.trace" if edits else "client.trace"
    rows = list(map(json.loads, (root / trace).read_text().splitlines()))
    result = []
    end = 0
    for (name, k, arg, x, _, _), row in zip(sequence(root, edits), rows, strict=True):
        c = row["counts"]
        if (
            (name, k, arg, x["case"])
            != (row["run"], row["k"], row["option"], row["case"])
            or row["start"] < end
            or row["end"] <= row["start"]
            or c["request_prefill_time_seconds_count"] != 1
            or c["draft_tokens"] != c["verified_tokens"]
            or (k != -1 and k * c["drafts"] != c["draft_tokens"])
            or "ms to first text" not in row["metrics"]
            or "tokens/s including initial delay" not in row["metrics"]
        ):
            raise ValueError("Unexpected client settings")
        same = (
            row["answer"] == x["reply"]
            and f"{x['generated']} tokens in " in row["metrics"]
            and f"finish {x['finish']}\n" in row["metrics"]
        )
        if same and any(
            c[field] != x["counts"][field]
            for field in (
                "drafts",
                "draft_tokens",
                "verified_tokens",
                "accepted_tokens",
            )
        ):
            raise ValueError("Draft counters differ from the matching response")
        end = row["end"]
        result.append(
            {
                "run": name,
                "case": x["case"],
                "option": arg or "default",
                "same": same,
                "mean_drafts": c["draft_tokens"] / c["drafts"],
                "total_s": row["end"] - row["start"],
                "passed": row["answer"].strip() == x["expected"]
                and "finish stop" in row["metrics"]
                if x["expected"] is not None
                else None,
            }
        )
    print(
        sum(x["same"] for x in result),
        "matching command-line responses of",
        len(result),
    )
    if edits:
        for k in ("default", "edit"):
            part = [r for r in result if r["option"] == k]
            duration = sum(r["total_s"] for r in part)
            n = sum(r["passed"] for r in part)
            print(
                k,
                n,
                "exact in",
                round(duration, 3),
                "s",
                round(60 * n / duration, 2),
                "per minute",
            )
        write(HERE / "edits-cli.csv", result)
    else:
        write(HERE / "client.csv", result)
    return rows


if __name__ == "__main__":
    if sys.argv[1:] == ["--live"]:
        live()
    elif sys.argv[1:] == ["--edits-live"]:
        live(True)
    elif len(sys.argv) == 1:
        offline()
        offline(True)
    else:
        raise SystemExit(
            "Use --live from the private server or no arguments to review the measurements."
        )
