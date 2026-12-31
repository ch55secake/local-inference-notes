"""Compare complete tokens at the start of an answer with the supplied text."""

import json
import random
from hashlib import sha256
from pathlib import Path
from statistics import median

import begin_cases
import begin_stats
import begin_tokens
import begin_trial
import edit_cases
import edit_stats
import name_tokens
import name_trial
import next_piece
import paired
import source_trials
from report import require

HERE = Path(__file__).resolve().parent
TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"


def digest(text):
    return sha256(text.encode()).hexdigest()


def lines(path):
    return list(map(json.loads, path.read_text().splitlines()))


def check_blocks(data):
    """Every cached token sequence was also encoded in full on the CPU."""
    folder = data / "name-fresh"
    rows = lines(folder / "blocks.jsonl")
    original = begin_stats.render_checks(data, True)
    require(len(rows) == len(original) == 114, "name token counts")
    result = {}
    for r in rows:
        key = r["panel"], r["size"], r["case"]
        require(
            key not in result
            and all(r[k] == v for k, v in original[key].items())
            and r["positions"] == r["begun"]
            and r["new"] >= 0
            and r["cached"] + r["new"] > 0
            and r["cached"] >= 0
            and len(r["tokens_sha256"]) == 64,
            key,
        )
        result[key] = r
    return result


def read(data):
    folder = data / "name-fresh"
    info = check_blocks(data)
    long = begin_stats.render_checks(data)
    cases = [*edit_cases.cases(), *begin_cases.cases()]
    records = lines(folder / "pieces.jsonl")
    require(len(records) == len(cases) == 36, "token boundary cases")
    for i, (case, row) in enumerate(zip(cases, records, strict=True)):
        key = case["id"]
        panel = "pilot" if i < 12 else "fresh"
        require(
            row["case"] == key
            and row["name"] == case["source"].split("(", 1)[0].rstrip()
            and row["tokenizer_sha256"] == TOKENIZER
            and row["paren"] == 7,
            key,
        )
        for n in (32768, 49152, 65536):
            a = info[panel, n, key]
            b = long[panel, n, key]
            require(
                a["begun"] + 1 == b["begun"]
                and a["free"] == b["free"]
                and len(row["name_tokens"]) == a["begun"] - a["free"]
                and a["rendered"] == b["rendered"]
                and a["hash"] == b["hash"],
                key,
            )
        for kind in ("source", "expected"):
            t = row[kind]
            require(
                t["sha256"] == digest(case[kind])
                and t["matches_name"]
                and not t["matches_paren"]
                and t["id"] != row["paren"]
                and t["piece"].startswith("(")
                and len(t["piece"]) >= 2
                and case[kind].startswith(row["name"] + t["piece"] + t["after"]),
                key,
            )
        require(
            row["source"]["id"] == row["expected"]["id"]
            and row["source"]["piece"] == row["expected"]["piece"],
            key,
        )
        yield {
            "panel": panel,
            "case": key,
            "name": row["name"],
            "supplied": row["paren"],
            "spanning": row["source"]["id"],
            "token": row["source"]["piece"],
            "name_matches": int(row["source"]["matches_name"]),
            "paren_matches": int(row["source"]["matches_paren"]),
            "following": row["expected"]["after_id"],
        }


def diagnostics(data, part):
    folder = data / "name-fresh"
    check = (folder / (part + ".check")).read_text().strip().split()
    require(
        check
        == [
            sha256((HERE / "next_piece.py").read_bytes()).hexdigest(),
            "../probe/next_piece.py",
        ],
        part,
    )
    pieces = {r["case"]: r for r in read(data)}
    names = check_blocks(data)
    doc = source_trials.archive(65536, source_trials.collect())
    records = lines(folder / (part + ".jsonl"))
    sequence = list(enumerate(begin_cases.cases()))
    random.Random(265144).shuffle(sequence)
    require(len(records) == 2 * len(sequence) == 48, part)
    runs = {}
    for panel, name in (("fresh", "begin-fresh"), ("name", "name-fresh")):
        runs[panel] = {
            r["case"]: r
            for r in edit_stats.read(data / name, panel=panel)
            if r["size"] == 65536 and r["mode"] == "begun"
        }
    it = iter(records)
    for i, c in sequence:
        key = c["id"]
        info = names["fresh", 65536, key]
        entry = pieces[key]
        question = c["source"] + "\n\n" + c["instruction"] + begin_tokens.SUFFIX
        text = (
            "".join(
                "<|im_start|>user\n" + s.strip() + "<|im_end|>\n"
                for s in (doc, question)
            )
            + name_tokens.HEADER
            + entry["name"]
        )
        out = {"case": key, "part": part}
        for variant in next_piece.plan(i):
            row = next(it)
            name = variant == "name"
            if part == "choice":
                extra = [] if name else [entry["supplied"]]
                tail = "" if name else "("
            else:
                extra = [entry["spanning"]] if name else row["extra"]
                tail = entry["token"]
                if not name:
                    require(len(extra) >= 2 and extra[0] == entry["supplied"], key)
            require(
                row["variant"] == variant
                and row["case"] == key
                and row["part"] == part
                and row["base"] == info["tokens_sha256"]
                and row["text"] == digest(text + tail)
                and row["extra"] == extra
                and row["input"] == info["begun"] + len(extra)
                and row["finish"] in ("stop", "length")
                and row["piece"],
                key,
            )
            out[variant + "_id"] = row["output"]
            out[variant + "_token"] = repr(row["piece"])
            out[variant + "_expected"] = int(
                row["output"] == entry["following" if part == "split" else "spanning"]
            )
            if part == "choice":
                prev = runs["name" if name else "fresh"][key]
                out[variant + "_same_start"] = int(
                    prev["reply"].startswith(entry["name"] + tail + row["piece"])
                )
                if not name:
                    # The standalone '(' has already been supplied. Its corresponding
                    # reference token cannot be the next token at this position.
                    del out["paren_expected"]
                    out["paren_newline"] = int(row["piece"].startswith("\n"))
        out["equal_next"] = int(out["name_id"] == out["paren_id"])
        yield out


def compared(data, panel):
    """Keep both control commands and record the literal first characters."""
    rows = {}
    for mode in ("fresh", panel):
        path = data / begin_stats.dirname(mode)
        rows[mode] = [
            x for x in edit_stats.read(path, panel=mode) if x["case"] != "load"
        ]
    tokens = {p["case"]: p for p in read(data)}
    a, b = [
        [
            (x, y) if x["mode"] == "free" else (y, x)
            for x, y in zip(c[::2], c[1::2], strict=True)
        ]
        for c in rows.values()
    ]
    for (u, v), (w, z) in zip(a, b, strict=True):
        key = u["case"]
        require(all((x["case"], x["size"]) == (key, u["size"]) for x in (v, w, z)), key)
        p = tokens[key]
        expected = p["name"] + p["token"]
        yield {
            "panel": panel,
            "size": u["size"],
            "case": key,
            "same_control": int((u["reply"], u["finish"]) == (w["reply"], w["finish"])),
            "paren_has_piece": int(v["reply"].startswith(expected)),
            "name_has_piece": int(z["reply"].startswith(expected)),
            "paren_newline": int(v["reply"].startswith(p["name"] + "(\n")),
            "control": w["correct"],
            "name": z["correct"],
            "paren": v["correct"],
            "name_pass": z["accepted"],
            "control_pass": w["accepted"],
            "same_hit": int(z["reused"] == w["reused"]),
        }


def cache_pairs(data):
    """Keep the same prefix and vary CPU text reuse on the very same worker."""
    folder = data / "name-cache"
    require(
        (folder / "manifest.txt").read_bytes()
        == (data / "focus-name/manifest.txt").read_bytes()
        and (folder / "cache.check").read_text().strip()
        == "Name continuation eligible for text reuse",
        "cache switch worker",
    )
    tokens = check_blocks(data)
    digests = dict(
        reversed(x.split()) for x in (folder / "extra.check").read_text().splitlines()
    )
    require(
        digests
        == {
            "ask_name.py": name_trial.PROGRAM_HASH,
            "samples/fresh.json": digest(
                json.dumps(begin_cases.cases(), indent=2) + "\n"
            ),
            "../probe/name_trial.py": sha256(
                (HERE / "name_trial.py").read_bytes()
            ).hexdigest(),
        },
        "name cache files",
    )
    rows = list(edit_stats.read(folder, panel="cache"))
    prior = 0
    for r in rows:
        extra = r["elapsed_s"] - prior - r["command_s"] - r["checks_s"]
        require(-1e-5 <= extra <= 0.5 and rows[0]["epoch"] == r["epoch"], r["case"])
        prior = r["elapsed_s"]
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        a, b = sorted((left, right), key=lambda r: r["mode"] == "blocks")
        case = a["case"]
        require(
            (a["mode"], b["mode"]) == ("whole", "blocks")
            and case == b["case"]
            and (a["slot"] != b["slot"])
            and a["turn"] != b["turn"]
            and a["input"] == b["input"] == tokens["fresh", a["size"], case]["begun"],
            case,
        )
        yield {
            "size": a["size"],
            "function": case,
            "whole_first": int(a["turn"] == 0),
            "same_reply": int((a["reply"], a["finish"]) == (b["reply"], b["finish"])),
            "same_reuse": int(a["reused"] == b["reused"]),
            **{
                r["mode"] + "_" + key: r[key]
                for r in (a, b)
                for key in (
                    "input",
                    "output",
                    "correct",
                    "first_text_ms",
                    "command_s",
                    "checks_s",
                    "reused",
                    "slot",
                )
            },
        }


def cache_results(pairs):
    for size in (*begin_trial.SIZES, 0):
        rows = [
            r
            for r in pairs
            if r["function"] != "load" and (not size or r["size"] == size)
        ]
        opens = [
            r
            for r in pairs
            if r["function"] == "load" and (not size or r["size"] == size)
        ]
        totals = {
            "size": size or "all",
            "pairs": len(rows),
            "same_reply": sum(x["same_reply"] for x in rows),
            "same_gpu": sum(x["same_reuse"] for x in rows),
            "earlier": sum(
                x["blocks_first_text_ms"] < x["whole_first_text_ms"] for x in rows
            ),
            "faster": sum(x["blocks_command_s"] < x["whole_command_s"] for x in rows),
            "median_first_saved_ms": median(
                x["whole_first_text_ms"] - x["blocks_first_text_ms"] for x in rows
            ),
        }
        for mode in ("whole", "blocks"):
            totals[mode + "_first_ms"] = median(
                x[mode + "_first_text_ms"] for x in rows
            )
            totals[mode + "_command_s"] = round(
                sum(x[mode + "_command_s"] for x in rows), 6
            )
            totals[mode + "_load_s"] = round(
                sum(x[mode + "_command_s"] for x in opens), 6
            )
            totals[mode + "_exact"] = sum(x[mode + "_correct"] for x in rows)
        sums = [
            [
                sum(x[mode + "_command_s"] for x in rows if x["function"] == fn)
                for fn in sorted({r["function"] for r in rows})
            ]
            for mode in ("whole", "blocks")
        ]
        estimate, left, right = paired.resample(
            *sums, seed=begin_trial.SEED, percentage=True
        )
        totals.update(
            percent=round(estimate, 3), p025=round(left, 3), p975=round(right, 3)
        )
        yield totals


def tables(data, out, csv_file):
    if not (data / "name-fresh/pieces.jsonl").is_file():
        return
    csv_file(out / "argument_tokens.csv", read(data))
    paired = []
    for panel in ("name", "fast"):
        if (data / begin_stats.dirname(panel) / "client.jsonl").is_file():
            if panel == "fast":
                receipt = (data / "focus-name/cache.check").read_text().strip()
                require(receipt == "Name continuation eligible for text reuse", panel)
            paired.extend(compared(data, panel))
    if paired:
        csv_file(out / "argument_pairs.csv", paired)
    if (data / "name-cache/client.jsonl").is_file():
        pairs = list(cache_pairs(data))
        csv_file(out / "name_cache.csv", pairs)
        csv_file(out / "name_cache_summary.csv", cache_results(pairs))
    for part in ("choice", "split"):
        if (data / "name-fresh" / (part + ".jsonl")).is_file():
            csv_file(out / ("next_" + part + ".csv"), diagnostics(data, part))
