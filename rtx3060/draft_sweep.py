"""Compare learned draft lengths using common prompts and identical-reply subsets."""

import csv
from statistics import median

from paired import metrics, root

base = "qmatch"
tags = [
    x
    for x in ("qe2", "qe3", "qe3b", "qe5b")
    if (root / (x + "-writing.jsonl")).exists()
]
gen = {
    t: list(metrics(base, t, "new_code")) + list(metrics(base, t, "writing"))
    for t in tags
}
with (root.parent / "generation.csv").open("w") as out:
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "subset",
            "profile",
            "prompts",
            "identical_replies_vs_baseline",
            "same_ast_vs_baseline",
            "output_tokens",
            "seconds",
            "speedup",
            "median_decode_tps",
            "output_tps_including_prefill",
        ]
    )
    for label, idx in [
        ("all", list(range(12))),
        ("without_duration_parser", [i for i in range(12) if i != 10]),
        ("first_six", list(range(6))),
        (
            "same_text_across_every_run",
            [i for i in range(12) if all(gen[t][i]["same_text"] for t in tags)],
        ),
    ]:
        for t in [base, *tags]:
            rs = [gen[tags[0] if t == base else t][i] for i in idx]
            for i in idx:
                assert len({gen[n][i]["input"] for n in tags}) == 1
            which = "first" if t == base else "second"
            old = sum(r["first_ms"] for r in rs) / 1000
            elapsed = sum(r[which + "_ms"] for r in rs) / 1000
            tokens = sum(r[which + "_tokens"] for r in rs)
            vals = [
                label,
                t,
                len(rs),
                sum(r["same_text"] for r in rs) if t != base else "",
                sum(r["same_python_ast"] for r in rs) if t != base else "",
                tokens,
                round(elapsed, 3),
                round(old / elapsed, 3),
                round(median(r[which + "_decode"] for r in rs), 2),
                round(tokens / elapsed, 2),
            ]
            w.writerow(vals)
