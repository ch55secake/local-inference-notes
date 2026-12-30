"""Make a single-file prompt and response comparison with no client dependencies."""

import json
import re
from statistics import median

from review import DATA, ROOT, generated, lines, seconds, stream


def segments(text):
    words = list(re.finditer(r"\w+", text))
    seen = set()
    spans = []
    for idx in range(len(words) - 11):
        gram = tuple(w[0].casefold() for w in words[idx : idx + 12])
        if gram in seen:
            start = words[idx].start()
            end = words[idx + 11].end()
            if spans and start <= spans[-1][1]:
                spans[-1][1] = end
            else:
                spans.append([start, end])
        seen.add(gram)
    parts = []
    pos = 0
    for a, b in spans:
        parts.extend([text[pos:a], text[a:b]])
        pos = b
    parts.append(text[pos:])
    assert "".join(parts) == text
    return parts


def sample(r):
    return {
        "text": segments(r["reply"]),
        "s": r["e2e_ms"] / 1e3,
        "tok": r["generated"],
        "stream": r["decode_tps"],
        "first": r["visible_ms"],
        "gap": r["gapmax"],
        "dup": r["dup12"],
        "end": r["finish"],
    }


def group(rows):
    return {
        "s": seconds(rows),
        "tok": generated(rows),
        "stream": stream(rows),
        "first": median(r["visible_ms"] for r in rows),
        "worst": max(r["dup12"] for r in rows),
        "gap": max(r["gapmax"] for r in rows),
        "stops": sum(r["finish"] == "stop" for r in rows),
        "replies": [sample(r) for r in rows],
    }


def generate(groups):
    suites = []
    groups = dict(groups)
    for (source, mode), rows in list(groups.items()):
        if source in ("fiveold", "wsfive") and len(rows) == 5:
            groups[source + "-last", mode] = rows[-2:]
    for title, short, first, default, spec in [
        (
            "Cheese essays",
            "The five prompts from the terminal, replayed after warmup with seed 359. The original 33-second wait is shown separately.",
            4,
            2,
            [
                ("Original quick", "fiveold", "q"),
                ("Sprint normal", "wsfive", "b"),
                ("Sprint quick", "wsfive", "v"),
                ("Sprint raw", "wsfive", "q"),
                ("Sprint write", "wsfive", "i"),
                ("Swift normal", "fiveold", "b"),
                ("Swift quick", "wxfive", "v"),
            ],
        ),
        (
            "New writing",
            "Twelve prompts set aside before the installed comparison, including three long essays. The old quick settings are labeled raw on the new client.",
            4,
            2,
            [
                ("Swift raw", "wxblind", "q"),
                ("Sprint normal", "wsblind", "b"),
                ("Sprint quick", "wsblind", "v"),
                ("Sprint raw", "wsblind", "q"),
                ("Swift normal", "wxblind", "b"),
                ("Swift quick", "wxblind", "v"),
            ],
        ),
        (
            "Everyday mix",
            "Eighteen earlier prompts spanning essays, short messages, email, explanations, code and fiction. Repeated text can be necessary in code.",
            0,
            1,
            [
                ("Swift normal", "wxstrict", "b"),
                ("Sprint normal", "wsstrict", "b"),
                ("Sprint quick", "wsstrict", "v"),
                ("Sprint raw", "wsstrict", "q"),
                ("Swift raw", "wxstrict", "q"),
                ("Swift quick", "wxstrict", "v"),
            ],
        ),
        (
            "Original weights",
            "Same 4B checkpoint and draft settings. Only the output scoring differs between these two pilot runs.",
            2,
            1,
            [
                ("Original scores", "wcstrict", "b"),
                ("Rescored top 64", "wbstrict", "b"),
            ],
        ),
        (
            "4B vs 9B",
            "Four short essays with the same seed and output limit. The 4B pilot used the projection and draft size selected for Sprint. The two models can choose very different answer lengths.",
            0,
            1,
            [
                ("4B pilot normal", "wbshort", "b"),
                ("9B normal", "wyshort", "b"),
                ("9B quick", "wyshort", "v"),
                ("9B raw", "wyshort", "q"),
                ("4B pilot raw", "wbshort", "q"),
                ("Swift 4B normal", "oldshort", "b"),
                ("Swift 4B raw", "oldshort", "q"),
            ],
        ),
        (
            "When speed misleads",
            "The last two cheese prompts. A pilot proposed six tokens at a time using the old unrestricted sampler. All replies here hit the same 1,536-token limit. Look at the highlighted text.",
            0,
            2,
            [
                ("Six proposals", "waguard", "q"),
                ("Original quick", "fiveold-last", "q"),
                ("Sprint quick", "wsfive-last", "v"),
                ("Sprint raw", "wsfive-last", "q"),
                ("Sprint normal", "wsfive-last", "b"),
                ("Swift 9B quick", "wytail", "v"),
            ],
        ),
    ]:
        if not all((source, mode) in groups for name, source, mode in spec):
            continue
        sets = [groups[source, mode] for name, source, mode in spec]
        asks = [r["prompt"] for r in sets[0]]
        assert all([r["prompt"] for r in s] == asks for s in sets)
        suites.append(
            {
                "title": title,
                "note": short,
                "index": first,
                "choice": default,
                "asks": asks,
                "runs": [
                    {"name": name, "mode": mode, **group(rows)}
                    for (name, _, mode), rows in zip(spec, sets, strict=True)
                ],
            }
        )
    orig = json.loads((DATA / "observed.json").read_text())
    starts = []
    for tag, label in [
        ("we", "Cold sampler test"),
        ("ws", "Sprint 4B"),
        ("wx", "Swift 4B"),
        ("wz", "Sprint restart"),
        ("wy", "Swift 9B"),
    ]:
        cli = DATA / f"{tag}start.cli"
        if not cli.exists():
            continue
        ready = json.loads((DATA / f"{tag}.warm").read_text())
        first = lines(cli)[0]
        starts.append(
            {
                "title": label,
                "launch": ready["health_s"],
                "warm": ready["warm_s"],
                "first": first["visible_ms"],
                "finish": first["seconds"],
            }
        )
    rerun = []
    for mode in ["q", "v"]:
        if ("wzfive", mode) in groups and ("wsfive", mode) in groups:
            first = groups["wsfive", mode]
            second = groups["wzfive", mode]
            assert [(r["prompt"], r["seed"]) for r in first] == [
                (r["prompt"], r["seed"]) for r in second
            ]
            rerun.append(
                {
                    "n": len(second),
                    "same": sum(
                        a["reply"] == b["reply"]
                        for a, b in zip(first, second, strict=True)
                    ),
                    "tps": generated(second) / seconds(second),
                    "max_gap": max(r["gapmax"] for r in second),
                }
            )
    shell = []
    for suffix, label in [
        ("wall", "Starting Python"),
        ("interactive", "Client already open"),
    ]:
        path = DATA / ("wz" + suffix + ".report")
        if not path.exists():
            continue
        rows = lines(path)
        shell.append(
            {
                "label": label,
                "n": len(rows),
                "first": median(r["first_wall_ms"] for r in rows),
                "http": median(r["first_request_ms"] for r in rows),
            }
        )
    data = json.dumps(
        {
            "suites": suites,
            "original": orig,
            "starts": starts,
            "shell": shell,
            "rerun": rerun,
        },
        ensure_ascii=True,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    html = (ROOT / "reader.template").read_text()
    assert html.count("%%RESULTS%%") == 1
    (ROOT / "compare.html").write_text(html.replace("%%RESULTS%%", data))
