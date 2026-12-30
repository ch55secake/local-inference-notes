"""Freeze 16 additional Go and JavaScript functions for the longer copy trial.

The fixed records and IDs are sufficient for replay. Use --tokenizer only to
regenerate them from the Git snapshot and pinned tokenizer metadata.
"""

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import deck

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = "95caec32121ef80cef4fba748d883bc08bb7d92d"
DATA = HERE / "transfer.jsonl"
FILES = ("client/ask.go", "client/ask_test.go", "explorer/browser.html.in")
SUFFIX = (
    " Return the entire edited {language} function exactly, including its signature and any comments."
    " Keep all other text, blank lines and indentation unchanged. No code fences or prose."
)

# The order alternates languages. Each language covers every change twice.
CHANGES = (
    (
        "transmit",
        "literal",
        "Change the HTTP client timeout from 180 to 105 seconds.",
        "180 * time.Second",
        "105 * time.Second",
    ),
    (
        "filter",
        "rename",
        "Rename the local variable buttons to entries throughout.",
        "buttons",
        "entries",
    ),
    (
        "body",
        "insert",
        'Insert the line body["n"] = 1 immediately before the final return. Indent with one tab.',
        "\treturn json.Marshal(body)",
        '\tbody["n"] = 1\n\treturn json.Marshal(body)',
    ),
    (
        "chooseStudy",
        "delete",
        "Remove only the line that sets the source link href.",
        ' $("source").href=series.source;\n',
        "",
    ),
    (
        "stream",
        "rename",
        "Rename the scanner variable sc to scanner throughout.",
        "sc",
        "scanner",
    ),
    (
        "draw",
        "literal",
        "Change the width threshold from 530 to 610 and the wide tick count from 5 to 6.",
        "w>530?5:3",
        "w>610?6:3",
    ),
    (
        "TestRequests",
        "delete",
        "Delete the comment line about expected bodies.",
        "\t// Expected bodies come from the unmodified Stride Python client.\n",
        "",
    ),
    (
        "svg",
        "insert",
        """Insert the line e.setAttribute("focusable","false"); immediately after the element is created. Indent with one space.""",
        ' const e=document.createElementNS("http://www.w3.org/2000/svg",tag);',
        ' const e=document.createElementNS("http://www.w3.org/2000/svg",tag);\n e.setAttribute("focusable","false");',
    ),
    (
        "main",
        "literal",
        "Change the process exit code from 1 to 2.",
        "os.Exit(1)",
        "os.Exit(2)",
    ),
    (
        "readBlock",
        "rename",
        "Rename the local variable edges to bounds throughout.",
        "edges",
        "bounds",
    ),
    (
        "run",
        "insert",
        "Insert the comment // Single request on its own line immediately before the call to io.ReadAll. Indent with one tab.",
        "\tb, err := io.ReadAll",
        "\t// Single request\n\tb, err := io.ReadAll",
    ),
    (
        "inspect",
        "delete",
        "Delete the line updating the elapsed time text.",
        ' $("elapsed").textContent=dur(t);\n',
        "",
    ),
    (
        "TestEventStream",
        "rename",
        "Rename the buffer variable b to reply throughout.",
        "b",
        "reply",
    ),
    (
        "stats",
        "literal",
        'Change the label "Same answer" to "Same text".',
        '"Same answer"',
        '"Same text"',
    ),
    (
        "report",
        "delete",
        "Remove only the final if block that warns when the finish reason is length.",
        '\n\tif m.finish == "length" {\n\t\tfmt.Fprintln(out, "Output reached the token limit and may be incomplete.")\n\t}',
        "",
    ),
    (
        "renderDifference",
        "insert",
        "Insert the line if(!c)return; before the first statement. Indent it with one space.",
        ' const panel=$("changes");',
        ' if(!c)return;\n const panel=$("changes");',
    ),
)


def functions():
    for file in FILES:
        text = subprocess.check_output(
            ["git", "show", SOURCE + ":" + file], cwd=ROOT
        ).decode()
        pattern = r"^(?:func (?:\([^\)]+\) )?|function )(\w+)\([^\n]*?\{[^\n]*\n(?:(?!^\}).*\n)*^\}"
        for m in re.finditer(pattern, text, re.MULTILINE):
            yield m[1], (file, m[0])


def item(number, file, code):
    name, kind, instruction, old, new = CHANGES[number - 1]
    assert file in FILES
    if kind == "rename":
        assert not re.search(r"\b" + new + r"\b", code)
        expected, count = re.subn(r"\b" + old + r"\b", new, code)
        assert count >= 2
    else:
        assert code.count(old) == 1 and old != new
        expected = code.replace(old, new)
    language = "Go" if file.endswith(".go") else "JavaScript"
    msg = code + "\n\n" + instruction + SUFFIX.format(language=language)
    return {
        "case": f"transfer-{number:02d}-{name}",
        "prompt": msg,
        "group": "transfer",
        "temperature": 0,
        "cap": 768,
        "seed": 17,
    }, expected


def freeze(path):
    from tokenizers import Tokenizer

    deck.screen.file_digest(
        path, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    )
    tok = Tokenizer.from_file(str(path))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    sources = dict(functions())
    data = []
    for j, (name, *_) in enumerate(CHANGES, 1):
        file, code = sources[name]
        row, expected = item(j, file, code)
        text = deck.proof.format_message(row["prompt"])
        ids = tok.encode(text, add_special_tokens=False).ids
        length = len(tok.encode(expected, add_special_tokens=False).ids)
        assert length + 1 < row["cap"] and len(ids) + row["cap"] + 32 <= 1536, (
            name,
            length,
            len(ids),
        )
        data.append(
            {
                "file": file,
                "name": name,
                "code": code,
                "ids": ids,
                "length": length,
                "digest": hashlib.sha256(text.encode()).hexdigest(),
            }
        )
    DATA.write_text("".join(json.dumps(d, separators=(",", ":")) + "\n" for d in data))


def load(check=False):
    rows = []
    refs = {}
    inputs = {}
    records = deck.analyse.read(DATA)
    assert len(records) == len(CHANGES) == 16
    sources = dict(functions()) if check else None
    counts = Counter()
    for i, (meta, (name, kind, *_)) in enumerate(zip(records, CHANGES, strict=True), 1):
        file = meta["file"]
        code = meta["code"]
        assert name == meta["name"]
        if sources is not None:
            assert sources[name] == (file, code)
        row, want = item(i, file, code)
        txt = deck.proof.format_message(row["prompt"])
        assert hashlib.sha256(txt.encode()).hexdigest() == meta["digest"]
        ids = meta["ids"]
        assert all(type(t) is int and 0 <= t < 248320 for t in ids)
        assert (
            0 < meta["length"] + 1 < row["cap"] and len(ids) + row["cap"] + 32 <= 1536
        )
        key = row["case"]
        rows.append(row)
        refs[key] = want
        inputs[key] = ids
        counts[file.endswith(".go"), kind] += 1
    assert len(counts) == 8 and set(counts.values()) == {2}
    return rows, inputs, refs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--snapshot", action="store_true")
    args = p.parse_args()
    if args.tokenizer:
        freeze(args.tokenizer)
    _, inputs, _ = load(args.snapshot)
    sizes = list(map(len, inputs.values()))
    print(
        len(sizes),
        "Go and JavaScript edits checked,",
        min(sizes),
        "to",
        max(sizes),
        "input tokens",
    )
