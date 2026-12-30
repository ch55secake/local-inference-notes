"""Rebuild the expected edits from the supplied sources and cross-check every score."""

import ast
import json
from pathlib import Path

from paired import parsed

d = Path(__file__).resolve().parent
source = ast.parse((d / "edits.py").read_text())
short = next(
    ast.literal_eval(stmt.value)
    for stmt in source.body
    if isinstance(stmt, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "cases" for t in stmt.targets)
)
expected = {
    "edits": short,
    "fresh": json.loads((d / "fresh.json").read_text()),
    "transfer": json.loads((d / "transfer.json").read_text()),
}
count = 0
for path in sorted((d / "results").glob("*.jsonl.scores")):
    group = path.name.removesuffix(".jsonl.scores").split("-")[-1]
    if group not in expected:
        continue
    rows = list(map(json.loads, path.with_suffix("").read_text().splitlines()))
    s = list(map(json.loads, path.read_text().splitlines()))
    assert len(s) == len(rows) == len(expected[group]) == 6, path
    for i, ((order, old, new, code), row, score) in enumerate(
        zip(expected[group], rows, s)
    ):
        assert row["task"].startswith(order + " ") and row["task"].endswith(
            "\n\n" + code + "\n"
        ), (path, i)
        assert code.count(old) > 0 and old != new
        intended = parsed(code.replace(old, new))
        actual = parsed(row["requests"][0]["reply"])
        assert intended is not None and (intended == actual) == score["ast_match"], (
            path,
            i,
        )
        assert score["case"] == i and score["generated"] == row["gen"]
        count += 1
print(
    f"Recomputed {count} edit checks from the original text. All recorded scores agree."
)
