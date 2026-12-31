"""Check each second question against the actual answer on its own connection."""

import hashlib
import json
from statistics import median

import recall
import turn_tokens
import turn_trial as trial
from report import require


def validate(rows):
    count = 2 + 4 * len(trial.QUESTIONS)
    require(len(rows) == len(trial.SIZES) * count, "turn count")
    items = iter(rows)
    for size in trial.SIZES:
        planned = trial.steps(size, *recall.archive(size, trial.TRIAL))
        previous = None
        for _ in range(count):
            case, turns, hint, answer, limit, meta = planned.send(previous)
            r = next(items)
            require(
                r["case"] == case
                and all(r[k] == v for k, v in meta.items())
                and r["sha256"]
                == hashlib.sha256(
                    json.dumps(turns, ensure_ascii=False).encode()
                ).hexdigest()
                and ("tail_tokens" in r) == bool(hint)
                and (r["seed"], r["limit"], r["temperature"], r["drafts"])
                == (731, limit, 0, 4)
                and r["expected"] == answer
                and (r["kind"] != "load" or r["reused"] == 0)
                and size - 2048 < r["input_tokens"] < size + 3000,
                case,
            )
            if r["kind"] == "follow":
                require(
                    previous["kind"] == "write" and previous["salt"] == r["salt"], case
                )
            previous = r
        require(next(planned, None) is None, "trailing task")
    return rows


def audit(rows, receipts):
    """The tokenization audit runs after timing and cannot create a prefix hit."""
    grouped = list(turn_tokens.renders(rows))
    require(len(grouped) == len(receipts) == 48, "chat tokenizer receipts")
    for (row, prev, _, text, reply), token in zip(grouped, receipts, strict=True):
        require(
            token["case"] == row["case"]
            and token["prompt_hash"] == turn_tokens.digest(text)
            and token["reply_hash"] == turn_tokens.digest(reply)
            and token["prompt"] == prev["input_tokens"]
            and token["follow"] == row["input_tokens"]
            and token["reused"] == row["reused"]
            and token["reencoded"] > 0
            and 0
            <= token["common"]
            <= min(token["follow"], token["prompt"] + token["reencoded"]),
            row["case"],
        )
        yield {
            "size": row["size"],
            "topic": row["topic"],
            "mode": row["mode"],
            "input": token["prompt"],
            "generated": prev["generated"],
            "reencoded": token["reencoded"],
            "common": token["common"],
            "reused": token["reused"],
            "difference": token["common"] - token["prompt"],
            "unused": token["common"] - token["reused"],
        }


def pairs(rows, first, total):
    for n in trial.SIZES:
        raw = [r for r in rows if r["size"] == n and r["kind"] != "load"]
        for a, b, c, d in zip(*[iter(raw)] * 4, strict=True):
            (left, x), (right, y) = sorted(((a, b), (c, d)), key=lambda z: z[0]["mode"])
            require(
                left["sha256"] == right["sha256"]
                and left["slot"] != right["slot"]
                and (x["mode"], y["mode"]) == trial.METHODS
                and x["expected"] == y["expected"]
                and x["topic"] == y["topic"],
                x["case"],
            )
            result = {
                "size": n,
                "topic": x["topic"],
                "retain_first": int(y["position"] == 0),
                "same_history": int(
                    (left["reply"], left["finish"]) == (right["reply"], right["finish"])
                ),
                "same_answer": int(
                    (x["reply"], x["finish"]) == (y["reply"], y["finish"])
                ),
            }
            for prev, r in ((left, x), (right, y)):
                values = {
                    "previous_input": prev["input_tokens"],
                    "previous_reused": prev["reused"],
                    "generated": prev["generated"],
                    "finish": prev["finish"],
                    "write_s": round(total([prev]), 6),
                    "input": r["input_tokens"],
                    "reused": r["reused"],
                    "computed": r["input_tokens"] - r["reused"],
                    "first_ms": round(first(r), 4),
                    "prefill_ms": round(r["prefill_ms"], 4),
                    "total_s": round(total([r]), 6),
                    "correct": int(r["correct"]),
                }
                result.update({r["mode"] + "_" + k: v for k, v in values.items()})
            result["extra_reuse"] = y["reused"] - x["reused"]
            result["saved_ms"] = round(first(x) - first(y), 4)
            yield result


def slices(pairs):
    """Separate identical answers from pairs that sent different previous text."""
    for label, select in (
        ("same_answer", lambda x: x["same_history"]),
        (
            "same_answer_warm",
            lambda x: (
                x["same_history"]
                and x["normal_previous_reused"]
                and x["retain_previous_reused"]
            ),
        ),
        ("different_answer", lambda x: not x["same_history"]),
        ("longer_hit", lambda x: x["extra_reuse"] > 0),
        ("no_longer_hit", lambda x: x["extra_reuse"] <= 0),
    ):
        items = [r for r in pairs if select(r)]
        if not items:
            continue
        yield {
            "selection": label,
            "pairs": len(items),
            "earlier": sum(x["saved_ms"] > 0 for x in items),
            "more_reuse": sum(x["extra_reuse"] > 0 for x in items),
            "median_saved_ms": round(median(x["saved_ms"] for x in items), 2),
            **{
                mode + "_" + k: round(fn(x[mode + "_" + k] for x in items), 6)
                for mode in trial.METHODS
                for k, fn in (
                    ("first_ms", median),
                    ("correct", sum),
                    ("write_s", sum),
                    ("total_s", sum),
                )
            },
        }


def summary(pairs):
    for n in (*trial.SIZES, 0):
        rows = [p for p in pairs if n == 0 or p["size"] == n]
        out = {"size": n or "all", "pairs": len(rows)}
        for k in ("same_history", "same_answer"):
            out[k] = sum(p[k] for p in rows)
        out.update(
            {
                "more_reuse": sum(p["extra_reuse"] > 0 for p in rows),
                "less_reuse": sum(p["extra_reuse"] < 0 for p in rows),
                "extra_reuse": sum(p["extra_reuse"] for p in rows),
                "wins": sum(p["saved_ms"] > 0 for p in rows),
                "median_saved_ms": round(median(p["saved_ms"] for p in rows), 2),
            }
        )
        for m in trial.METHODS:
            misses = [p for p in rows if p[m + "_previous_reused"] == 0]
            out[m + "_write_miss"] = len(misses)
            out[m + "_write_miss_s"] = round(sum(p[m + "_write_s"] for p in misses), 6)
            out[m + "_follow_miss"] = sum(p[m + "_reused"] == 0 for p in rows)
            out[m + "_full_s"] = round(
                sum(p[m + "_write_s"] + p[m + "_total_s"] for p in rows), 6
            )
            for key in ("correct", "computed", "write_s", "total_s"):
                name = m + "_" + key
                out[name] = round(sum(p[name] for p in rows), 6)
            for key in ("first_ms", "prefill_ms"):
                name = m + "_" + key
                out[name] = round(median(p[name] for p in rows), 2)
        yield out
