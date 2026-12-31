"""Reconstruct a proposed Python function from short, literal changes.

Do not evaluate a model's output, import it, write a source file or guess when
a fragment does not match. Every operation indexes the original source.
"""

import io
import json
import keyword
import re
import tokenize

from target import function_only

FORMAT = r"""
Return only a JSON array of edits to the function above. Each edit is one of:
["replace", "exact old text", "new text"] replaces every exact occurrence. For insertion, include the same adjacent text on both sides. For deletion, use "" as the new text. Preserve spaces and escape newlines as \n inside JSON strings.
["rename", "old_identifier", "new_identifier"] renames Python names everywhere, including parameters, without changing strings or comments.
Use the shortest unambiguous old text. Apply all edits to the original function without overlap. No explanation or code fences."""


def names(source, old, new):
    if not all(s.isidentifier() and not keyword.iskeyword(s) for s in (old, new)):
        raise ValueError("Both names must be Python identifiers.")
    ends = [0, *(m.end() for m in re.finditer("\n", source))]
    depth = 0
    for t in tokenize.generate_tokens(io.StringIO(source).readline):
        kind = tokenize.tok_name[t.type]
        # Newer Python versions tokenize the contents of f-strings.
        if kind in ("FSTRING_START", "TSTRING_START"):
            depth += 1
        elif kind in ("FSTRING_END", "TSTRING_END"):
            depth -= 1
        elif not depth and t.type == tokenize.NAME and t.string == old:
            start = ends[t.start[0] - 1] + t.start[1]
            yield start, start + len(old), new


def literals(source, old, new):
    start = 0
    while (i := source.find(old, start)) >= 0:
        yield i, i + len(old), new
        start = i + len(old)


def reconstruct(source, answer, reason):
    if reason != "stop":
        raise ValueError("The proposed changes were incomplete.")
    source = source.strip("\r\n")
    raw = answer.strip()
    fence = re.fullmatch(r"```(?:json)?\n(.*)\n```", raw, flags=re.DOTALL)
    try:
        edits = json.loads(fence[1] if fence else raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid JSON changes.") from exc
    if not isinstance(edits, list) or not 1 <= len(edits) <= 16:
        raise ValueError("Expected one to sixteen changes.")
    changes = []
    # A faulty replacement may identify every character of a long function.
    budget = len(source) + 16384
    for item in edits:
        if (
            not isinstance(item, list)
            or len(item) != 3
            or not all(isinstance(x, str) for x in item)
        ):
            raise ValueError("Each change needs three strings.")
        kind, old, new = item
        if kind not in ("rename", "replace") or not old or old == new:
            raise ValueError("Invalid or empty change.")
        locate = names if kind == "rename" else literals
        count = len(changes)
        try:
            for match in locate(source, old, new):
                budget -= len(new)
                if budget < 0 or len(changes) >= 4096:
                    raise ValueError("Proposed changes are too large.")
                changes.append(match)
        except (tokenize.TokenError, IndentationError) as exc:
            raise ValueError("Cannot tokenize this function.") from exc
        if len(changes) == count:
            raise ValueError("A requested fragment is missing.")
    parts = []
    cursor = 0
    for start, end, new in sorted(changes):
        if start < cursor:
            raise ValueError("Overlapping changes.")
        parts.extend((source[cursor:start], new))
        cursor = end
    parts.append(source[cursor:])
    updated = "".join(parts)
    if updated.strip() == source.strip():
        raise ValueError("The suggestion does not change the function.")
    return function_only(source, updated, reason)
