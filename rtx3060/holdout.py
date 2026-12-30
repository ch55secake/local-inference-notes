"""Unseen Python tasks. Timing only, with no generated code execution."""

from measure import a, run

assert not a.output.exists()
specifications = [
    "Implement a bounded Python LRU class with get(key) and put(key, value). Use OrderedDict, raise ValueError for nonpositive capacity, return None on miss, update recency on read and write. Include three small assertions.",
    "Write iter_batches(items, max_count, max_bytes) in Python. Yield lists of bytes objects respecting both limits. Preserve order, accept single-pass iterators and reject oversized items and nonpositive limits with ValueError. Show one example assertion.",
    "Implement a Python function column_number(label) converting an uppercase Excel column label like AA to a one-based integer. Reject invalid characters and empty strings. Include tests for Z and AAA.",
    "Write a Python function reconcile(old, new) returning a tuple of sorted lists (added, removed, changed) for two mappings with string keys. Compare values with equality. Include two assertions, one involving a None value.",
    "Implement the Python generator tail_lines(chunks) that consumes an iterator of arbitrary string chunks. Yield lines without LF or CRLF endings. Preserve empty lines and return the last unterminated line if present. Handle CRLF split across chunks. Include two asserts.",
    "Implement a Python function retry_delays(attempts, start, cap) that returns an iterator of delays doubling from start to cap, with at most attempts values. Raise ValueError for negative arguments. Include a short docstring and two assertions.",
]
for prompt in specifications:
    run(0, 640, 1, natural=prompt + " Use the standard library. Return code only.")
