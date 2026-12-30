"""Generate the standalone, offline results browser from the raw paired traces."""

import argparse
import json
import re
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from itertools import pairwise, zip_longest
from pathlib import Path

import caller
import labels

ROOT = Path(__file__).resolve().parents[1]
Q = ROOT / "rtx3060/qwen35"
sys.path.insert(0, str(ROOT / "vocabulary"))
import analyse
import proof
from stage import prompts


def lines(name):
    return analyse.read(Q / name)


def item_name(row):
    text = row["prompt"]
    if row.get("group") == "transfer":
        method = re.match(r"func (?:\([^)]*\) )?(\w+)\(", text)
        function = re.match(r"function (\w+)\(", text)
        if method:
            return f"Go · {method.group(1)}()"
        if function:
            return f"JS · {function.group(1)}()"
    f = re.search(r"^def (\w+)\(", text, re.MULTILINE)
    if f:
        return f.group(1) + "()"
    if row["case"].startswith("cheese-"):
        return (
            "Short essay",
            "Long essay",
            "Really long",
            "Really, really long",
            "Really × 3",
        )[int(row["case"].split("-")[1])]
    return text[:72].rstrip() + ("…" if len(text) > 72 else "")


def point(r):
    ct = r["counts"]
    t = r["e2e_ms"]
    chunks = r["chunks"]
    assert 0 < chunks[0][0] <= chunks[-1][0] <= t and chunks[-1][1] == r["generated"]
    right = r.get("right", r.get("correct"))
    return {
        "stop": r["finish"] == "stop",
        "exact": right,
        "text": r["reply"],
        "ms": round(t, 3),
        "chunks": [[round(s, 2), i] for s, i in chunks],
        "first": round(r["visible_ms"], 2),
        "visible": round(
            max((b - a for a, b in pairwise(r["visible_chunks_ms"])), default=0), 2
        ),
        "input": r["input_tokens"],
        "count": r["generated"],
        "steps": ct.get("drafts"),
        "faults": sum(
            n for k, n in r["proc"].items() if k.endswith(("majflt", "major_faults"))
        ),
        "stall": round(
            r["proc"].get("io_stall_us", r["proc"].get("io_us", 0)) / 1000, 2
        ),
    }


def missed(expected, actual):
    """Only differing lines, with independent one-based reference and reply numbers."""
    left = expected.strip().split("\n")
    right = actual.strip().split("\n")
    diffs = []
    replay = left.copy()
    for tag, a, b, c, d in SequenceMatcher(
        None, left, right, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        diffs.append([a + 1, c + 1, left[a:b], right[c:d]])
        replay[c : c + b - a] = right[c:d]
    assert replay == right
    return diffs


def pack(key, name, title, labels, description, source, paired):
    cases = []
    for a, b in paired:
        assert a["case"] == b["case"] and a.get("seed") == b.get("seed")
        prompt = a["prompt"]
        b_prompt = b["prompt"] if b["prompt"] != prompt else ""
        expected = a.get("expected")
        if expected is not None and not isinstance(expected, str):
            expected = json.dumps(expected)
        left, right = point(a), point(b)
        if key == "stalls":
            for raw, display in ((a, left), (b, right)):
                display["sampled"] = raw["sampling"]
                display["read"] = raw["proc"]["read_bytes"]
        same = left["text"] == right["text"]
        if expected:
            for display in (left, right):
                if display["exact"] is False:
                    display["diff"] = missed(expected, display["text"])
        if same:
            right.pop("text")
            if left.get("diff") == right.get("diff"):
                right.pop("diff", None)
        prefix = a.get("title_prefix", "")
        if "pass_label" in a:
            prefix = f"Pass {a['pass_label']}"
        cases.append(
            {
                "title": (prefix + " · " if prefix else "") + item_name(a),
                "prompt": prompt,
                "alt": b_prompt,
                "expected": expected,
                "same": same,
                "a": left,
                "b": right,
            }
        )
        if not same and not expected and "ids" in a and "ids" in b:
            ids = zip_longest(a["ids"], b["ids"])
            index = next((i for i, (x, y) in enumerate(ids) if x != y), None)
            if index is not None:
                cases[-1]["shared"] = index
        if "pieces" in a and (a["ids"] == b["ids"] or a.get("divergence")):
            if a.get("divergence"):
                cases[-1]["divergence"] = a["divergence"]
                cases[-1]["other"] = b["pieces"]
            else:
                assert same
            cases[-1]["pieces"] = a["pieces"]
            for raw, display in ((a, left), (b, right)):
                display["absent"] = raw["absent"]
                display["k"] = raw["k"]
                if "corrected" in raw:
                    display["corrected"] = raw["corrected"]
                if raw["k"] == 0:
                    display["steps"] = len(raw["chunks"]) - 1
    assert cases
    return {
        "id": key,
        "name": name,
        "title": title,
        "labels": labels,
        "desc": description,
        "source": source,
        "cases": cases,
    }


def pairing(rows, select):
    batches = defaultdict(dict)
    for row in rows:
        idx = select(row)
        if idx is None:
            continue
        if idx not in (0, 1):
            raise AssertionError(idx)
        group = batches[row["case"]]
        if idx in group:
            raise ValueError("Duplicate arm")
        group[idx] = row
    return [(d[0], d[1]) for d in batches.values()]


def paired_engine(run, group, left, right, deck, ref, idx=0):
    folder = analyse.DATA / run
    config = json.loads((folder / "experiment.json").read_text())
    chosen = analyse.capture(folder, deck, ref)
    pieces = labels.decode(analyse.DATA / "lists") if group in labels.GROUPS else {}
    inputs = proof.inputs(deck)
    cases = {r["case"]: r for r in deck}
    rows = []
    for r in chosen:
        if r["group"] != group or r["rep"] != idx or r["setting"] not in (left, right):
            continue
        key = r["case"]
        r.update(prompt=cases[key]["prompt"], expected=ref.get(key))
        if pieces and all(t in pieces for t in r["ids"]):
            text = [pieces[t] for t in r["ids"]]
            assert "".join(text) == r["reply"]
            support, _ = proof.support(r["arm"], inputs[key], config["rows"])
            proof.audit(r, support)
            r["absent"] = [
                i
                for i, t in enumerate(r["ids"], 1)
                if t < proof.bank.TAIL and t not in support
            ]
            r["pieces"] = text
        rows.append(r)
    return pairing(rows, lambda r: (left, right).index(r["setting"]))


def render():
    out = []
    deck = list(prompts())
    cases = {r["case"]: r for r in deck}
    ref = analyse.answers()
    for group, tag, name, title, description, option, setting in [
        (
            "new-edits",
            "edits",
            "Edit a function · vocabulary",
            "What ends a draft early?",
            "Four proposals per step, with normal verification. The second drafter uses an output-based list with 256 slots reserved for prompt tokens. Inspect the blocks below the chart to see where a missing ID forced an early stop.",
            "Output + input",
            "output+input@4",
        ),
        (
            "new-edits",
            "prompt",
            "Edit a function · prompt only",
            "What do 256 slots buy?",
            "The English list stays in place. The second drafter can replace its last 256 rows with pieces of the current input. Both sides pay for preparation inside the timed request.",
            "With input",
            "english+input@4",
        ),
        (
            "new-code",
            "code",
            "Write new code · vocabulary",
            "Which tokens matter for new code?",
            "Both settings propose four tokens. Only the fixed list of allowed draft tokens changes. Five pairs reached their length cap. Output equality checks consistency and does not score functional correctness.",
            "Output",
            "output@4",
        ),
        (
            "new-chat",
            "messages",
            "Write a message · vocabulary",
            "Does the gain carry over to chat?",
            "Each prompt uses the same seed and a temperature of 0.7. Sampled text can change when the proposal list changes. Check the length and content before comparing the speeds.",
            "Output",
            "output@4",
        ),
    ]:
        out.append(
            pack(
                tag,
                name,
                title,
                ["English", option],
                description,
                "vocabulary/README.md",
                paired_engine("lists", group, "english@4", setting, deck, ref),
            )
        )
    for run, tag, title, note in [
        (
            "installed-reverse",
            "repeat",
            "How fast is the same edit?",
            "The two settings returned the same text on all 24 prompts. This repeat reversed the run order and warmed the server with longer inputs first.",
        ),
        (
            "installed",
            "initial",
            "One stall changes the average",
            "The first four-draft edit encountered 45 major page faults. Check the first request, then compare the time to first text with the warm repeat.",
        ),
    ]:
        rows = [
            r
            for r in analyse.capture(analyse.DATA / run, deck, ref)
            if r["group"] == "new-edits"
        ]
        for r in rows:
            r.update(prompt=cases[r["case"]]["prompt"], expected=ref[r["case"]])
        out.append(
            pack(
                tag,
                "Edited functions · "
                + ("warm repeat" if tag == "repeat" else "first pass"),
                title,
                ["Four drafts", "Six drafts"],
                note,
                "vocabulary/README.md",
                pairing(rows, lambda r: {4: 0, 6: 1}[r["k"]]),
            )
        )
    pos = lines("stride/data/position.trace")
    out.append(
        pack(
            "instruction",
            "Instruction placement",
            "Where should the edit request go?",
            ["Instruction first", "Instruction last"],
            "Six proposals per step in both settings. Only the position of the edit instruction changes. The reference includes spacing, comments and every line of the function.",
            "rtx3060/qwen35/stride/README.md",
            pairing(
                pos,
                lambda r: (
                    {"placement-first": 0, "placement-last": 1}.get(r["suite"])
                    if r["k"] == 6
                    else None
                ),
            ),
        )
    )
    daily = []
    for fname in ("everyday", "hold"):
        for r in lines("stride/data/" + fname + ".jsonl"):
            r["case"] = fname + "-" + r["case"]
            daily.append(r)
    out.append(
        pack(
            "chat",
            "Everyday chat",
            "How does ordinary chat feel?",
            ["Two drafts", "Four drafts"],
            "These 30 messages mix explanations, correspondence, fiction and code. All stopped naturally. Sampling at temperature 0.7 means two settings can produce different answers.",
            "rtx3060/qwen35/stride/README.md",
            pairing(daily, lambda r: {2: 0, 4: 1}.get(r["k"])),
        )
    )
    out.append(
        pack(
            "essays",
            "Essays · normal and relaxed",
            "What does a higher rate buy?",
            ["Normal", "Relaxed, raw"],
            "These historical cheese essays show a failure mode. Relaxed verification can repeat text and change facts. The 1,536-token cap cuts off several answers. This setting is excluded from normal-mode comparisons.",
            "rtx3060/qwen35/warm/README.md",
            pairing(
                lines("warm/data/wsfive.jsonl"),
                lambda r: {"b": 0, "q": 1}.get(r["tag"].split("-")[0]),
            ),
        )
    )
    import extra

    out.extend(extra.panels(pack, paired_engine, deck, ref))
    out.append(caller.clocks())
    return out


def build(path):
    data = render()
    source = Path(__file__).with_name("browser.html.in").read_text()
    assert source.count("@@RESULTS@@") == 1
    content = (
        json.dumps(data, ensure_ascii=True, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    path.write_text(source.replace("@@RESULTS@@", content))
    print(
        f"Explorer: {len(data)} comparisons, {sum(len(x['cases']) for x in data)} examples, {path.stat().st_size:,} bytes"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "explorer.html")
    build(p.parse_args().out)
