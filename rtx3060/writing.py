"""Six additional Python requests with no supplied code. No model output is executed."""

from measure import a, run

assert not a.output.exists()

specifications = [
    "Write merge_ranges(ranges), taking an unsorted list of closed integer intervals represented by pairs. Merge overlapping intervals, preserve an actual gap, return sorted tuples, and leave the input unmodified. Reject reversed intervals with ValueError.",
    "Implement format_bytes(n) for nonnegative integer byte counts. Use B, KiB, MiB, GiB and TiB, stopping at TiB. Show bytes as an integer and all larger units with one decimal place. Reject negative inputs.",
    "Write top_words(lines, limit) to count consecutive ASCII letters as words, ignoring case. Return a list of at most limit (word, count) pairs sorted by descending count then ascending word. Handle a nonpositive limit.",
    "Write transpose(rows, missing=None) to transpose an iterable of ragged rows. Accept one-shot iterators, keep trailing values and fill absent entries with missing. Return a list of lists.",
    "Write parse_duration(text) that accepts a nonempty sequence of integer counts followed by h, m or s, such as 3h15m. Units may be omitted but each can appear at most once and must appear in descending order. Reject any other text with ValueError. Return total seconds.",
    "Write common_prefix(paths) to return the longest shared sequence of path components in relative slash-delimited paths as a single string. Ignore empty components. Empty input or no shared component should return an empty string. Assume there are no dot components.",
]
for task in specifications:
    run(
        0,
        1536,
        1,
        natural=task
        + " Use the Python standard library only. Include any imports and two meaningful assert examples. Return only the code.",
    )
