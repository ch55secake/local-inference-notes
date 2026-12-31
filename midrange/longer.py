"""Assemble a separate 13-slot research worker from either cache profile."""


def change(path, before, after, occurrences=1):
    old = path.read_text()
    if old.count(before) != occurrences:
        raise ValueError(f"Unexpected layout in {path.name} for {before!r}")
    path.write_text(old.replace(before, after))


def configure(root, *, int8=False):
    """Replace the eight-slot graph with thirteen, keeping six for the control.

    With this model the convolution stores 3+13 columns per layer and the
    combined recurrent state still fits a 576-token attention page. The
    draft window and the page-copy hook both check the page size at runtime.
    """
    launch = root / "swift/launch.sh"
    plugin = root / "swift/rake_swift"
    change(launch, '"num_speculative_tokens":8', '"num_speculative_tokens":13')
    change(launch, "[1,1,8]", "[1,1,13]")
    for script in ("serve.sh", "ask9.py"):
        change(root / script, "[2,3,4,6,7,8]", "[2,3,4,6,7,13]")
    change(root / "ask9.py", '"7","8","auto"', '"7","13","auto"')
    hook = plugin / "__init__.py"
    change(hook, "num_speculative_tokens > 8", "num_speculative_tokens > 13")
    change(hook, "at most eight drafts", "at most thirteen drafts")
    window = plugin / "window.py"
    change(window, "[1, 1, 8]", "[1, 1, 13]")
    change(window, "8: [0, 8, 7,", "13: [0, 13, 7,")
    change(window, "owner.num_spec_tokens == 8", "owner.num_spec_tokens == 13", 2)
    change(window, "(2, 3, 4, 6, 7, 8)", "(2, 3, 4, 6, 7, 13)", 2)
    change(window, "return 8\n", "return 7\n")
    router = plugin / "source_proposals.py"
    change(router, "width in (6, 7)", "width in (6, 13)")
    change(router, "num_speculative_tokens != 8", "num_speculative_tokens != 13")
    change(router, "num_speculative_steps != 8", "num_speculative_steps != 13")
    change(router, "num_speculative_tokens=8,", "num_speculative_tokens=13,")
    change(router, "eight-slot greedy", "thirteen-slot greedy")
    change(router, '"num_speculative_tokens": 7', '"num_speculative_tokens": 13')
    policy = plugin / "backoff.py"
    change(policy, "Seven uses lookup", "Thirteen uses lookup")
    change(policy, "width == 7", "width == 13")
    change(policy, "advance > 8", "advance > 14")
    # A verification group has at most fourteen queries. Keep all target
    # pages and restrict only the MTP layer to its usual recent pages.
    change(plugin / "pages.py", "1 <= q <= 9", "1 <= q <= 14")
    change(plugin / "draft.py", "max_query_len <= 9", "max_query_len <= 14")
    change(plugin / "mixed.py", "max_query_len <= 9", "max_query_len <= 14")
    if int8:
        wider_int8(plugin / "mixed.py")
        return
    target = plugin / "wide.py"
    change(target, "five to nine", "five to fourteen")
    change(target, "length <= 9", "length <= 14")
    change(target, "max_query_len <= 9", "max_query_len <= 14")
    change(
        target,
        "nine = private(wide, MAX_3D_QUERY_LEN=9)",
        "nine = private(wide, MAX_3D_QUERY_LEN=9)\n"
        "fourteen = private(configure(64, 32, 4, 2), MAX_3D_QUERY_LEN=14)",
    )
    change(
        target,
        "    return (nine if length == 9 else wide)(**args)",
        "    if length > 9:\n        return fourteen(**args)\n"
        "    return (nine if length == 9 else wide)(**args)",
    )


def wider_int8(target):
    """Use the native scale layout. Only verification groups of 10–14 change."""
    change(
        target,
        "def short(**args):",
        "fourteen = private(wide, MAX_3D_QUERY_LEN=14)\n\n\ndef short(**args):",
    )
    change(
        target,
        "    if 3 <= n <= 9 and q.shape[0] <= 64:",
        """    if 10 <= n <= 14 and q.shape[0] <= 64:
        segments = 32
        launch = fourteen
    elif 3 <= n <= 9 and q.shape[0] <= 64:""",
    )
