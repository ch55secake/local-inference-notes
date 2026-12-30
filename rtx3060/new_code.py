"""Control prompts without a provided implementation. No generated code is run."""

import os

from measure import a, run

assert not a.output.exists()
prompts = [
    "Write a Python function dedupe(items) to remove duplicates from a list of strings while keeping the first occurrence in order. Include two assert examples.",
    "Implement Python function chunks(text, limit), which returns a list of slices of at most limit characters. Reject nonpositive limit with ValueError. Include two assert examples.",
    "Implement Python function count_words(text) counting words ignoring case. Split on whitespace and return a plain dictionary. Include two assert examples.",
    "Write the Python function rotate_left(items, n) which rotates a list by n elements to the left without modifying the input. Handle an empty list and negative n. Include two assert examples.",
    "Write a Python function first_duplicate(items) returning the first repeated string in order of second occurrence or None. Include two assert examples.",
    "Implement Python function clamp(value, low, high) that returns value limited to the inclusive range [low, high]. Include two assert examples.",
]
for prompt in prompts:
    run(
        0,
        int(os.environ.get("NEW_CODE_LIMIT", "192")),
        1,
        natural=prompt + " Output Python code only.",
    )
