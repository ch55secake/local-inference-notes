"""A small, intentionally copy-heavy task. Compare ASTs without running generated code."""

import ast
import json
import os
import re
from pathlib import Path

from measure import a, run

cases = [
    (
        "Change only the default chunk size from 32 to 64.",
        "size=32",
        "size=64",
        '''def iter_chunks(items, size=32):
    """Yield consecutive chunks, including the final partial chunk."""
    if size <= 0:
        raise ValueError("chunk size must be positive")
    pending = []
    for item in items:
        pending.append(item)
        if len(pending) == size:
            yield pending
            pending = []
    if pending:
        yield pending''',
    ),
    (
        "Replace the method call lower() with casefold().",
        "lower()",
        "casefold()",
        '''def unique_names(names):
    """Return the first spelling of each distinct name."""
    seen = set()
    output = []
    for raw in names:
        label = raw.strip()
        if not label:
            continue
        key = label.lower()
        if key in seen:
            continue
        seen.add(key)
        output.append(label)
    return output''',
    ),
    (
        "Rename the local variable 'groups' to 'by_owner' throughout.",
        "groups",
        "by_owner",
        '''def group_events(events):
    """Group IDs by owner while preserving arrival order."""
    groups = {}
    for event in events:
        identifier = event.get("id")
        owner = event.get("owner")
        if not owner or identifier is None:
            continue
        if owner not in groups:
            groups[owner] = []
        groups[owner].append(identifier)
    return groups''',
    ),
    (
        "Make the upper bound inclusive by changing '< high' to '<= high'.",
        "< high",
        "<= high",
        '''def select_window(samples, low, high):
    """Collect the timestamp and value of each selected sample."""
    if low > high:
        raise ValueError("invalid window")
    output = []
    for row in samples:
        stamp = row["timestamp"]
        if low <= stamp < high:
            output.append((stamp, row["value"]))
    return output''',
    ),
    (
        "Change only the fallback label from 'unknown' to 'other'.",
        '"unknown"',
        '"other"',
        '''def totals_by_category(records):
    """Add amounts by category, skipping absent amounts."""
    totals = {}
    for record in records:
        amount = record.get("amount")
        if amount is None:
            continue
        category = record.get("category") or "unknown"
        if category not in totals:
            totals[category] = 0
        totals[category] += amount
    return totals''',
    ),
    (
        "Change the delimiter given to split from comma to vertical bar.",
        'split(",")',
        'split("|")',
        '''def parse_columns(line):
    """Trim each field, then reject empty or duplicate labels."""
    labels = []
    seen = set()
    for field in line.split(","):
        label = field.strip()
        if not label:
            raise ValueError("empty column")
        if label in seen:
            raise ValueError("duplicate column")
        seen.add(label)
        labels.append(label)
    return labels''',
    ),
]


def match(expected, reply):
    # Ignore markdown fences and whitespace, never execute a reply.
    text = reply.strip()
    m = re.fullmatch(
        r"\x60{3}(?:python|py)?\s*\n?(.*?)\s*\x60{3}", text, flags=re.DOTALL
    )
    if m:
        text = m.group(1)
    try:
        return ast.dump(ast.parse(text)) == ast.dump(ast.parse(expected))
    except (ValueError, SyntaxError, RecursionError):
        return False


which = os.environ.get("FRESH_EDITS", "0")
fresh = which in ("1", "2")
if fresh:
    cases = json.loads(
        Path(__file__)
        .with_name("transfer.json" if which == "2" else "fresh.json")
        .read_text()
    )

score = Path(str(a.output) + ".scores")
assert not score.exists() and not a.output.exists()
for i, (action, old, new, code) in enumerate(cases):
    expected = code.replace(old, new)
    assert expected != code and match(expected, expected)
    prompt = f"{action} Return the entire Python function with that one edit. Preserve the docstring and every unrelated line. No commentary or markdown.\n\n{code}\n"
    if fresh:
        prompt = f"{action} Return the entire Python snippet with only this change. Keep all other lines. No commentary or markdown.\n\n{code}\n"
    (result,) = run(0, 1024 if fresh else 240, 1, natural=prompt)
    correct = match(expected, result["reply"])
    row = {
        k: result[k] for k in ("prompt", "generated", "ttft_ms", "e2e_ms", "decode_tps")
    }
    with score.open("a") as out:
        out.write(json.dumps(dict(case=i, ast_match=correct, **row)) + "\n")
    print("case", i + 1, "AST match", correct, flush=True)
