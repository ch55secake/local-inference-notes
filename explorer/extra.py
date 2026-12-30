"""Transform independently verified follow-up results into paired explorer rows."""

import sys
from pathlib import Path

import blocks

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / x) for x in ("vocabulary", "lookup", "sampling", "dflash", "projection")
]


def observations(rows, records, group, left, right):
    items, inputs, refs = records
    labels = blocks.lexicon() if group in ("unseen", "transfer") else None
    prompts = {r["case"]: r["prompt"] for r in items}
    pairs = {}
    for row in rows:
        if row["group"] != group or row["setting"] not in (left, right):
            continue
        code = row["case"]
        key = (row["rep"], code)
        pair = pairs.setdefault(key, {})
        assert row["setting"] not in pair
        pair[row["setting"]] = dict(
            row,
            prompt=prompts[code],
            expected=refs.get(code),
            pass_label=row["rep"] + 1,
        )
    for key, pair in pairs.items():
        a, b = pair[left], pair[right]
        assert a["input_hash"] == b["input_hash"] and a["seed"] == b["seed"]
        assert (1 - key[0], key[1]) in pairs
        if labels:
            for row in (a, b):
                blocks.decorate(row, inputs[row["case"]], labels)
            if a["ids"] != b["ids"]:
                import stability

                a["divergence"] = stability.compare(a, b)["first_change"]
        yield a, b


def panels(pack, paired_engine, prompts, refs):
    out = []

    def add(key, name, title, labels, detail, source, pairs):
        p = pack(key, name, title, labels, detail, source, pairs)
        assert len(p["cases"]) == (32 if key in ("wide", "align") else 48)
        out.append(p)

    if (ROOT / "vocabulary/data/lengths/result.jsonl").exists():
        traces = []
        for i in range(2):
            for a, b in paired_engine(
                "lengths",
                "new-edits",
                "english@6",
                "english+input@8",
                prompts,
                refs,
                idx=i,
            ):
                traces.append((dict(a, pass_label=i + 1), b))
        add(
            "longer",
            "Edit a function · six or eight",
            "Can the drafter use a longer block?",
            ["Six drafts", "Input + eight"],
            "Each of the 24 functions appears twice. The edit setting with six proposals uses a static English list. The other uses eight proposals and reserves 256 rows for the prompt. Both use the same Sprint target.",
            "vocabulary/LENGTHS.md",
            traces,
        )
    if (ROOT / "lookup/data/result.jsonl").exists():
        import deck
        import results

        rows, _ = results.load()
        records = deck.load()
        for key, left, note, title, labels in [
            (
                "copy",
                "english+input@8",
                "Both methods make eight proposals. The first uses a neural draft adapted to the prompt. The second copies tokens near a matching position in the source.",
                "Can the source supply the next block?",
                ["Neural", "Weighted copy"],
            ),
            (
                "similar",
                "native@8",
                "One method matches a suffix of the visible history. The other looks for an approximate match in the prompt, giving more weight to recent tokens.",
                "How much does the copy rule matter?",
                ["Native", "Weighted copy"],
            ),
        ]:
            add(
                key,
                "Fresh edits · "
                + ("neural or copy" if key == "copy" else "copy rules"),
                title,
                labels,
                note
                + " We use the same Sprint target and greedy verification on two passes over 24 previously unseen functions.",
                "lookup/README.md",
                observations(rows, records, "unseen", left, "weighted@8"),
            )
    if (ROOT / "sampling/data/result.jsonl").exists():
        import assess
        import writing

        rows, choice = assess.load()
        scale = assess.trial.SCALES[choice]
        add(
            "proposals",
            "Writing · proposal temperature",
            "Does draft temperature affect writing speed?",
            ["Scale 0.8", f"Scale {scale:g}"],
            "Only the draft temperature changes. The target stays at 0.7. Each of 24 messages is tested with two seeds. The comparison uses the best alternative selected on a separate set of 30 messages.",
            "sampling/README.md",
            observations(rows, writing.load(), "writing", "stock", choice),
        )
    if (ROOT / "lookup/original/result.jsonl").exists():
        import deck
        import head_results

        rows, _, arms = head_results.load()
        top = arms[-1]
        width = top.split("@")[-1]
        for key, base, title, short in [
            ("longcopy", "weighted@8", "How long should a copied block be?", "Eight"),
            (
                "single",
                "single@0",
                "What does checking many tokens at once save?",
                "Single",
            ),
        ]:
            if base == top:
                continue
            note = (
                "Both methods copy tokens from the prompt for verification."
                if key == "longcopy"
                else "Single asks for one target decision at a time in the same speculative engine. Its scheduler still carries overhead."
            )
            add(
                key,
                "Original output head · "
                + ("length" if key == "longcopy" else "single or block"),
                title,
                [short, f"Copy {width}"],
                note
                + " This run keeps the AWQ checkpoint’s tied 16-bit output head. Results cover 24 functions, each repeated twice.",
                "lookup/ORIGINAL.md",
                observations(rows, deck.load(), "unseen", base, top),
            )
    wide_dir = ROOT / "lookup/wide"
    if (wide_dir / "result.jsonl").exists():
        import head_results
        import wide

        rows, _, arms = head_results.load(wide_dir, design=wide)
        base, test = arms[:2]
        width = test.split("@")[-1]
        add(
            "wide",
            "Go and JavaScript · longer copies",
            "What happens outside Python?",
            ["Copy 15", f"Copy {width}"],
            "The same original output head checks both lengths of native GPU lookup. Eight Go functions and eight JavaScript functions appear twice each. Exact edits preserve formatting.",
            "lookup/WIDE.md",
            observations(rows, wide.load(), "transfer", base, test),
        )
        add(
            "align",
            "Go and JavaScript · two copy rules",
            "How much does the choice of source position matter?",
            ["Native 15", "Weighted 15"],
            "Both policies propose 15 tokens. Native lookup matches a recent suffix. Weighted lookup combines up to twelve earlier tokens to choose a point in the source. This is a secondary comparison on 16 functions with two passes.",
            "lookup/WIDE.md",
            observations(rows, wide.load(), "transfer", "native@15", "weighted@15"),
        )
    if (ROOT / "dflash/data/result.jsonl").exists():
        import replay
        import writing

        rows, _ = replay.load()
        add(
            "parallel",
            "Writing · DFlash",
            "How much does scoring the draft cost?",
            ["Full", "Shortlist"],
            "The parallel drafter uses the complete vocabulary or a shortlist. The target retains its original output head. Each of 24 writing prompts appears twice with different seeds.",
            "dflash/README.md",
            observations(rows, writing.load(), "writing", "full", "output"),
        )
    if (ROOT / "projection/data/result.jsonl").exists():
        import verify_scores

        rows, _, _ = verify_scores.load()
        items = verify_scores.input_table()
        prompts = {d["case"]: d["prompt"] for d in items[0]}

        def timed_repeats():
            for first, second in verify_scores.repeats(rows):
                key = first["case"]
                extra = {
                    "prompt": prompts[key],
                    "expected": items[2][key],
                    "title_prefix": "Original" if first["head"] == "tied" else "Sprint",
                }
                yield dict(first, **extra), dict(second, **extra)

        add(
            "stalls",
            "First text · warm repeats",
            "Why did a warm request take 20 seconds to start?",
            ["First pass", "Second pass"],
            "Each pair ran twice with the same output layer and four proposals. The original layer and Sprint each handled 24 edits. Half-second GPU readings cover the whole card. Process counters cover each entire request.",
            "projection/README.md",
            timed_repeats(),
        )
        for key, a, b, label in [
            ("heads", "tied@4", "sprint@4", "Output scoring"),
            ("tied6", "tied@4", "tied@6", "Original head"),
            ("sprint6", "sprint@4", "sprint@6", "Sprint"),
        ]:
            different = key == "heads"
            add(
                key,
                "Writing · " + label,
                "What changes when we approximate Qwen’s scores?"
                if different
                else f"Should {label} propose six tokens?",
                ["Original", "Sprint"] if different else ["Four", "Six"],
                (
                    "The same draft proposes four tokens. Sprint approximates the target projection and recomputes its leading 64 scores. "
                    if different
                    else "The target scoring method stays fixed while the number of draft tokens changes. "
                )
                + "Each pair has the same prompt and seed. Sampled answers can differ.",
                "projection/README.md",
                observations(rows, items, "writing", a, b),
            )
    return out
