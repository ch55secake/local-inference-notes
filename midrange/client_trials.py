"""Verify the optional three-file terminal exercise against its generated fixtures."""

import hashlib
import json

import board
import check_client
import paths
import shift_stats
import try_projects

RUNS = {"projects": "tail", "projects-ends": "ends", "projects-spread": "spread"}
ARMS = {"tail": "anchors", "ends": "two", "spread": "spread", "during": "during"}


def fixtures():
    samples = {}
    for n in try_projects.SIZES:
        first, _, *rest = check_client.fixture(n)
        samples[n] = [first, *rest]
    return list(try_projects.visits(samples))


def check(file, policy, visits, require):
    originals = {}
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    require(len(rows) == len(visits) == 9, file)
    for i, (row, (name, stage, body, query, expected)) in enumerate(
        zip(rows, visits, strict=True), 1
    ):
        require(
            (row["file"], row["step"], row["policy"]) == (name, stage, policy)
            and row["sha256"]
            == hashlib.sha256((body + "\n" + query).encode()).hexdigest()
            and row["expected"] == expected,
            (file, i, "input"),
        )
        size = try_projects.SIZES[(i - 1) % 3]
        if stage == "open":
            require(row["reused"] == 0, (file, name, "uncached first read"))
            originals[name] = row["input"]
        require(
            originals[name] == row["input"]
            and abs(row["input"] - size) < 512
            and 0 <= row["reused"] < row["input"]
            and row["reused"] % 576 == 0
            and 0 < row["output"] <= 24
            and row["finish"] in ("stop", "length")
            and 0 < row["first_text_ms"] <= 1000 * row["client_s"] + 1
            and row["client_s"] <= row["command_s"] + 0.001
            and 0 <= row["checks_s"] < 600,
            (file, i, "client measurements"),
        )
        yield {
            "case": f"client-{policy}-{i}",
            "document": name,
            "visit": (i - 1) // 3 + 1,
            "step": i,
            "policy": ARMS[policy],
            "input_tokens": row["input"],
            "reused": row["reused"],
            "stage": stage,
            "option": policy,
            "first_text_ms": row["first_text_ms"],
            "client_s": row["client_s"],
            "command_s": row["command_s"],
            "checks_s": row["checks_s"],
            "correct": int(row["reply"] == expected and row["finish"] == "stop"),
        }


def observations(root, require):
    visits = None
    manifests = set()
    for name, policy in RUNS.items():
        folder = root / name
        data = folder / "client.jsonl"
        if not data.is_file():
            continue
        if visits is None:
            visits = fixtures()
        digest, filename = (folder / "manifest.txt").read_text().split()
        require(filename == "SHA256SUMS" and len(digest) == 64, folder)
        manifests.add(digest)
        require(len(manifests) == 1, "Client package changed across runs")
        rows = list(check(data, policy, visits, require))
        # This worker supports earlier checkpoints even for a control request.
        # The trace tells us whether each request actually enabled them.
        audit = paths.parse(
            folder / "client.check",
            iter(rows),
            "spread" if policy == "spread" else "anchors",
            require,
        )
        for row, trace in zip(rows, audit, strict=True):
            yield {
                **row,
                "pool_blocks": trace["pool_blocks"],
                "priority_attempts": trace["priority_attempts"],
                "extra_attempts": trace["extra_attempts"],
            }


def summary(root, rows, require):
    """Compare nine one-shot commands and the sampled GPU logging interval."""
    runs = {}
    for name, option in RUNS.items():
        visits = [r for r in rows if r["option"] == option]
        if not visits:
            continue
        runs[option] = visits
        require(len(visits) == 9, option)
        require(
            all(x["extra_attempts"] == 0 for x in visits) == (option == "ends"), option
        )
        for a, b in zip(next(iter(runs.values())), visits, strict=True):
            require(
                all(
                    a[k] == b[k]
                    for k in (
                        "document",
                        "input_tokens",
                        "step",
                        "stage",
                        "pool_blocks",
                    )
                ),
                (option, a["case"]),
            )
        readings = board.samples(root / name / "stage.gpu", require)
        start, stop = readings[0][0], readings[-1][0]
        # Use exactly the interval between the first and last power samples.
        # There is no attempt to infer the time of a specific command.
        joules, extra = board.integrate(readings, start, stop, lag=0)
        commands = sum(r["command_s"] for r in visits)
        checks = sum(r["checks_s"] for r in visits)
        require(extra == 0 and abs(commands + checks - (stop - start)) < 2, name)
        yield {
            "option": option,
            "correct": sum(r["correct"] for r in visits),
            "hits_on_return": sum(r["reused"] > 0 for r in visits[3:]),
            "open_client_s": round(sum(r["client_s"] for r in visits[:3]), 4),
            "return_client_s": round(sum(r["client_s"] for r in visits[3:]), 4),
            "client_s": round(sum(r["client_s"] for r in visits), 4),
            "command_s": round(commands, 4),
            "checks_s": round(checks, 4),
            "with_checks_s": round(commands + checks, 4),
            "board_sample_span_s": round(stop - start, 4),
            "sampled_wh": round(joules / 3600, 4),
        }


def during_smoke(root, require):
    """Keep the extra client out of the three-arm comparison."""
    folder = root / "projects-during"
    if not (folder / "client.jsonl").is_file():
        return
    digest, filename = (folder / "manifest.txt").read_text().split()
    require(filename == "SHA256SUMS" and len(digest) == 64, folder)
    rows = list(check(folder / "client.jsonl", "during", fixtures(), require))
    file = folder / "client.check"
    records = list(
        paths.parse(
            file, ({**row, "policy": "spread"} for row in rows), "anchors", require
        )
    )
    moves = list(shift_stats.audit(file, rows))
    active = list(shift_stats.during_audit(file.with_suffix(".live"), rows))
    require(moves and active, "missing placements")
    samples = board.samples(folder / "stage.gpu", require)
    duration = sum(row["command_s"] + row["checks_s"] for row in rows)
    require(abs(samples[-1][0] - samples[0][0] - duration) < 2, folder)
    for row, trace in zip(rows, records, strict=True):
        yield {
            **row,
            "pool_blocks": trace["pool_blocks"],
            "priority_attempts": trace["priority_attempts"],
            "extra_attempts": trace["extra_attempts"],
            "during_attempts": sum(t["case"] == row["case"] for t in active),
            "during_moves": sum(t["moved"] for t in active if t["case"] == row["case"]),
        }
