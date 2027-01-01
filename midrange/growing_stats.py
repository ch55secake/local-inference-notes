"""Rebuild both live terminal histories and compare their observed paths."""

import hashlib
import json
from statistics import median

import board
import elapsed
import growing_trial as trial
import mixed_stats
from report import require


def commands(folder):
    mixed_stats.verify_worker(folder)
    profile = folder.parent.name
    has_lookahead = profile in ("alignkey", "alignwrite", "turn91")
    aligned = has_lookahead or profile in ("alignend", "alignsafe")
    longer = folder.name == "returning"
    if longer:
        import return_trial as schedule
    elif aligned:
        import alignment_trial as schedule
    else:
        schedule = trial
    fixed = profile in ("fixedbase", "fixedfile", "fixedturn")
    if fixed:
        data = (folder.parents[1] / "room90/growing/commands.jsonl").read_bytes()
        reference = [json.loads(row) for row in data.splitlines()]
        require(len(reference) == 34, folder)
        source_sha = hashlib.sha256(data).hexdigest()
    ceiling = (
        73728
        if longer
        or aligned
        or profile in ("follow90", "turn90", "prior90", "fixedfile", "fixedturn")
        else 68608
    )
    latest = longer or aligned or profile in ("turn90", "prior90", "fixedturn")
    logs = schedule.logs()
    clients = {name: [] for name in logs}
    records = (folder / "commands.jsonl").read_text().splitlines()
    gaps = elapsed.read_checks(folder / "client-gaps.txt", require)
    openings = iter((folder / "states.check").read_text().splitlines())
    active = iter((folder / "paths.check").read_text().splitlines())
    lookahead = iter(
        (folder / "lookahead.check").read_text().splitlines() if has_lookahead else ()
    )
    pending = iter(
        (folder / "requested.check").read_text().splitlines()
        if profile == "turn91"
        else ()
    )
    last = 0
    require(
        len(records) == (40 if longer else 20 if aligned else 34)
        and all(
            (folder / receipt).read_bytes() == b""
            for receipt in ("routes.check", "fallback.check")
        ),
        folder,
    )
    for i, (command, line, gate) in enumerate(
        zip(schedule.plan(), records, gaps, strict=True)
    ):
        name, step, kind, reset, prompt, want = command
        r = json.loads(line)
        key = f"pair-1-0-{i}"
        if fixed:
            require(
                r["source_sha256"] == source_sha
                and all(
                    r[k] == reference[i][k]
                    for k in ("input", "case", "history", "reply", "prompt", "document")
                )
                and r["actual_reply"].strip(),
                key,
            )
        else:
            require("actual_reply" not in r and "source_sha256" not in r, key)
        generated = r["actual_reply"] if fixed else r["reply"]
        history = clients[name]
        require(
            r["case"] == key == gate.case
            and (r["replica"], r["block"], r["keep"]) == (1, 0, 1)
            and (r["size"], r["step"], r["kind"], r["reset"])
            == (name, step, kind, reset)
            and not reset
            and (r["prompt"], r["expected"]) == (prompt, want)
            and r["document"]
            == trial.pair_trial.history_trial.digest(logs[name][0].removesuffix("\n\n"))
            and r["history"] == trial.pair_trial.history_hash(history)
            and last <= gate.start <= gate.start + gate.seconds <= r["start"] + 0.00001
            and abs(r["start"] - gate.start - r["checks_s"]) < 0.01
            and gate.seconds <= r["checks_s"] + 0.00001
            and 0
            < r["first_token_ms"]
            <= r["first_text_ms"]
            <= r["client_s"] * 1000 + 1
            and 0 < r["client_s"] <= r["end"] - r["start"] + 0.001
            and r["finish"] in ("stop", "length")
            and 0 < r["output"] <= schedule.LIMIT
            and r["reply"].strip()
            and 0 <= r["reused"] < r["input"]
            and r["reused"] % 64 == 0
            and 63500 < r["input"] < 76500,
            key,
        )
        end = 0
        if kind == "open":
            flag, n, end, hit, mask, pages, intact, moved = map(
                int, next(openings).split()
            )
            require(
                flag == 1
                and n == r["input"]
                and hit == r["reused"] == 0
                and 0 < n - end < 256
                and end % 64 == 0
                and pages == (end - 1) // 576
                and 0 <= intact <= pages
                and 0 <= mask <= 3
                and moved == 0,
                key,
            )
        if latest and kind != "open":
            margin = 4 if longer or profile in ("prior90", "alignsafe") else 1
            if has_lookahead:
                margin = 5
            end = (r["input"] - margin) // 64 * 64
            if has_lookahead:
                observed = tuple(map(int, next(lookahead).split()))
                require(observed == (r["input"], 1, end), key)
        alive, mark, found, moved = "", "", "", ""
        if 16384 <= r["input"] <= ceiling:
            n, mark, found, alive, moved = map(int, next(active).split())
            require(
                (n, mark) == (r["input"], end)
                and (not found or (0 <= mark - found < 1152 and found % 64 == 0))
                and 0 <= alive <= 2
                and 0 <= moved <= (262 if latest else 246)
                and bool(alive) == bool(moved),
                key,
            )
        if profile == "turn91" and kind != "open" and 0 < r["input"] % 64 < 5:
            request = next(pending, None)
            require(request is not None, key)
            require(
                tuple(map(int, request.split())) == (r["input"], r["reused"], mark)
                and r["reused"] < mark,
                key,
            )
        history.extend((prompt, r["reply"]))
        last = r["end"]
        yield {
            "case": key,
            "log": name,
            "task": step,
            "kind": kind,
            "input": r["input"],
            "reused": r["reused"],
            "output": r["output"],
            "first_ms": r["first_text_ms"],
            "client_s": r["client_s"],
            "turn_s": round(r["end"] - r["start"], 6),
            "checks_s": round(r["checks_s"], 6),
            "finish": r["finish"],
            "paths": alive,
            "target": mark,
            "found": found,
            "moved": moved,
            "history": r["history"],
            "reply": generated,
            "expected": want or "",
            "correct": ""
            if want is None
            else int(generated.strip() == want and r["finish"] == "stop"),
        }
    require(next(openings, None) is None and next(active, None) is None, folder)
    require(next(lookahead, None) is None and next(pending, None) is None, folder)
    samples = board.samples(folder / "stage.gpu", require)
    if aligned or longer:
        board.chat_window([json.loads(s) for s in records], samples, require)
    else:
        require(abs(samples[-1][0] - samples[0][0] - last + gaps[0].start) < 2, folder)


def pairs(left, right):
    for a, b in zip(left, right, strict=True):
        result = {k: a[k] for k in ("case", "log", "task", "kind", "expected")}
        require(all(b[k] == v for k, v in result.items()), a["case"])
        same = a["history"] == b["history"]
        require(not same or a["input"] == b["input"], a["case"])
        yield {
            **result,
            "same_history": int(same),
            "same_reply": int((a["reply"], a["finish"]) == (b["reply"], b["finish"])),
            **{
                name + "_" + k: r[k]
                for name, r in (("base", a), ("more", b))
                for k in (
                    "input",
                    "reused",
                    "output",
                    "first_ms",
                    "client_s",
                    "turn_s",
                    "checks_s",
                    "paths",
                    "correct",
                    "finish",
                )
            },
        }


COMPARISONS = {
    "pool": ("room88", "room90"),
    "refresh": ("room88", "roomstep"),
    "extended": ("room90", "follow90"),
    "latest": ("follow90", "turn90"),
    "marker": ("turn90", "prior90"),
    "fixed": ("fixedbase", "fixedfile"),
    "fixed_tail": ("fixedfile", "fixedturn"),
    "fixed_repeat": ("room90", "fixedbase"),
}


def summary(rows, comparison="pool"):
    profiles = COMPARISONS[comparison]
    for kind in ("open", "write", "ticket", "all"):
        block = [x for x in rows if kind == "all" or x["kind"] == kind]
        same_prompt = [r for r in block if r["same_history"]]
        matching = [
            r
            for r in same_prompt
            if r["same_reply"] and r["base_output"] == r["more_output"]
        ]
        for label, profile in zip(("base", "more"), profiles, strict=True):
            fraction = 0.88 if profile in ("room88", "roomstep") else 0.90

            def values(key, block=block, label=label):
                return [r[label + "_" + key] for r in block]

            yield {
                "kind": kind,
                "profile": profile,
                "fraction": fraction,
                "turns": len(block),
                "same_history": sum(r["same_history"] for r in block),
                "same_reply": sum(r["same_reply"] for r in block),
                "same_history_first_s": round(
                    sum(values("first_ms", same_prompt)) / 1000, 4
                ),
                "matched": len(matching),
                "matched_output": sum(values("output", matching)),
                "matched_s": round(sum(values("client_s", matching)), 4),
                "max_input": max(values("input")),
                "reloaded": sum(
                    r["kind"] != "open" and not r[label + "_reused"] for r in block
                ),
                "median_first_ms": median(values("first_ms")),
                "slowest_ms": max(values("first_ms")),
                "output": sum(values("output")),
                "limited": values("finish").count("length"),
                "client_s": round(sum(values("client_s")), 4),
                "turn_s": round(sum(values("turn_s")), 4),
                "checks_s": round(sum(values("checks_s")), 4),
                "graded": sum(x != "" for x in values("correct")),
                "correct": sum(x for x in values("correct") if x != ""),
            }


def fixed_summary(reference, rows):
    """Score the live text even when the next turn uses the reference answer."""
    matched = list(pairs(reference, rows))
    require(
        len(matched) == 34 and all(x["same_history"] for x in matched),
        "Unequal reference prompts",
    )
    for section, block in (
        ("opens", matched[:2]),
        ("returns", matched[2:]),
        ("all", matched),
    ):
        lookup = [r for r in block if r["kind"] != "write"]
        times = [r["more_first_ms"] for r in block]
        yield {
            "section": section,
            "turns": len(block),
            "reloads": sum(not x["more_reused"] for x in block if x["kind"] != "open"),
            "matched": sum(
                x["same_reply"] and x["base_output"] == x["more_output"] for x in block
            ),
            "compared_to": "room90",
            "correct": sum(x["more_correct"] for x in lookup),
            "graded": len(lookup),
            "output": sum(x["more_output"] for x in block),
            "capped": sum(x["more_finish"] == "length" for x in block),
            "median_ms": median(times),
            "max_ms": max(times),
            "first_s": round(sum(times) / 1000, 4),
            "after_first_s": round(
                sum(x["more_client_s"] for x in block) - sum(times) / 1000, 4
            ),
            "client_s": round(sum(x["more_client_s"] for x in block), 4),
            "checks_s": round(sum(x["more_checks_s"] for x in block), 4),
        }


def token_boundaries(folder, recorded):
    """Check the same-log chain of token receipts against the timed requests."""
    receipts = iter(map(json.loads, (folder / "tokens.jsonl").read_text().splitlines()))
    last = {}
    digests = {}
    for turn, current in enumerate(recorded, 1):
        key = current["log"]
        if key in last:
            previous, before = last[key]
            case = next(receipts)
            source = case["before"]
            common = case["common"]
            marker = case["left_suffix"]
            require(
                (turn, key, previous, before["input"], current["input"])
                == (case["turn"], case["log"], case["previous"], source, case["after"])
                and 0 <= current["reused"] <= common < source
                and source - common == 4
                and marker == [248068, 271, 248069, 271]
                and len(case["right_suffix"]) == 6
                and marker[0] != case["right_suffix"][0]
                and all(type(t) is int and t >= 0 for t in case["right_suffix"]),
                current["case"],
            )
            for i, field in ((previous, "left_digest"), (turn, "right_digest")):
                d = case[field]
                require(
                    len(d) == 64
                    and all(ch in "0123456789abcdef" for ch in d)
                    and digests.setdefault(i, d) == d,
                    field,
                )
            found = before["found"]
            yield {
                "profile": folder.parent.name,
                "turn": turn,
                "log": key,
                "previous": previous,
                "before": source,
                "common": common,
                "last_safe": common // 64 * 64,
                "target": before["target"],
                "found": found,
                "beyond_match": "" if not found else int(found > common),
                "input": current["input"],
                "reused": current["reused"],
                "first_ms": current["first_ms"],
                "previous_digest": case["left_digest"],
                "digest": case["right_digest"],
            }
        last[key] = turn, current
    require(
        len(recorded) == {"alignment": 20, "returning": 40, "growing": 34}[folder.name]
        and len(set(digests.values())) == len(recorded)
        and next(receipts, None) is None,
        folder,
    )


def returning_pairs(left_folder, left, right_folder, right):
    """Compare the independent tokenizer receipts, including both first reads."""
    require(len(left) in (34, 40) and len(right) == 40, right_folder)

    def tokens(folder, rows):
        digests = {}
        for boundary in token_boundaries(folder, rows):
            digests[boundary["previous"]] = boundary["previous_digest"]
            digests[boundary["turn"]] = boundary["digest"]
        require(set(digests) == set(range(1, len(rows) + 1)), folder)
        return digests

    old = tokens(left_folder, left)
    new = tokens(right_folder, right)
    for turn, row in enumerate(pairs(left, right[: len(left)]), 1):
        same = old[turn] == new[turn]
        require(not row["same_history"] or same, (right_folder, turn))
        yield {
            "turn": turn,
            "reference": left_folder.parent.name,
            "profile": right_folder.parent.name,
            "same_token_ids": int(same),
            **row,
        }


def returning_summary(profile, rows, reference):
    """Compare the first 34 requests with prior90 before counting new switches."""
    first = list(pairs(reference, rows[:34]))
    require(len(rows) == 40 and len(first) == 34, profile)
    for name, start, end in (
        ("opens", 0, 2),
        ("repeated_returns", 2, 34),
        ("extra_switches", 34, 40),
        ("all", 0, 40),
    ):
        block = rows[start:end]
        waits = [item["first_ms"] for item in block]
        original = first[start:end]
        yield {
            "profile": profile,
            "sample": name,
            "turns": len(block),
            "compared_to_prior90": len(original),
            "same_history": sum(item["same_history"] for item in original),
            "same_reply": sum(item["same_reply"] for item in original),
            "same_reuse": sum(
                item["base_reused"] == item["more_reused"] for item in original
            ),
            "reloads": sum(
                not item["reused"] and item["kind"] != "open" for item in block
            ),
            "last_paths": block[-1]["paths"],
            "median_ms": median(waits),
            "max_ms": max(waits),
            "wait_s": round(sum(waits) / 1000, 3),
            "client_s": round(sum(item["client_s"] for item in block), 3),
            "checks_s": round(sum(item["checks_s"] for item in block), 3),
            "graded": sum(item["kind"] != "write" for item in block),
            "correct": sum(item["correct"] or 0 for item in block),
            "output": sum(item["output"] for item in block),
        }
