"""Rebuild the fixed Output list from the earlier vocabulary experiment."""

import hashlib
import json
import shutil
from pathlib import Path

from longer import change

VENDOR = Path(__file__).resolve().parents[1] / "vocabulary/vendor"
DIGEST = "b64b6dfcf5441eb995ddf77d3d37b018e91b88c56ad1b4c5774ad8fbfac1c388"


def build(order):
    source = (VENDOR / "draft_vocab_ids.json").read_bytes()
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError("Unexpected output list")
    ordinary = [v for v in json.loads(source) if v < 248032]
    missing = set(order).difference(ordinary)
    chosen = ordinary + [v for v in order if v in missing][:16]
    if (
        len(ordinary) != 40944
        or len(set(chosen)) != len(chosen)
        or len(chosen) != 40960
    ):
        raise ValueError("Unexpected number of ordinary rows")
    return chosen


def configure(root):
    """Change the proposal rows only. The worker scores all target IDs."""
    plugin = root / "swift/rake_swift"
    order = json.loads((plugin / "freq.json").read_text())["ids"]
    chosen = build(order)
    shutil.copyfile(VENDOR / "LICENSE", plugin / "OUTPUT-LICENSE")
    notice = (
        (VENDOR / "README.md")
        .read_text()
        .replace("](LICENSE)", "](OUTPUT-LICENSE)")
        .replace("../../rtx3060/qwen35/warm/SOURCES.md", "SOURCES.md")
        .replace("in this directory", "in the vendor directory")
    )
    (plugin / "OUTPUT.md").write_text(
        "This package uses the adapted 40,960-row list in output.json. "
        "The source array is in vocabulary/vendor in the research repository. "
        "The English ranking used for the sixteen replacements is credited in SOURCES.md.\n\n"
        + notice
    )
    (plugin / "output.json").write_text(
        json.dumps(
            {
                "source": "Adapted from HyperQwen and wordfreq. See OUTPUT.md and SOURCES.md.",
                "ids": chosen,
            },
            separators=(",", ":"),
        )
        + "\n"
    )
    change(plugin / "__init__.py", '"freq.json"', '"output.json"')


def comparisons(groups, original, candidate, matched, require, total, exact, streaming):
    """Keep greedy and sampled cases separate. Charge long waits to the method."""
    for suite in ("confirm", "practice"):
        baseline, changed = (groups[k, suite] for k in (original, candidate))
        matched(baseline, changed)
        cells = {}
        for x, y in zip(baseline, changed, strict=True):
            require(
                all(
                    x[k] == y[k]
                    for k in (
                        "case",
                        "kind",
                        "size",
                        "seed",
                        "temperature",
                        "limit",
                        "input_tokens",
                        "drafts",
                        "sha256",
                    )
                ),
                y["case"],
            )
            if x["expected"] is not None and (
                suite == "confirm" or x["kind"] == "load"
            ):
                name = "lookup"
            elif suite == "practice":
                name = "edit"
            else:
                group = (
                    "code" if x["kind"] in ("schema", "shell", "extract") else "prose"
                )
                name = group + ("-sample" if x["temperature"] else "-greedy")
            for label in (name, "all"):
                cells.setdefault(label, []).append((x, y))

        for label, rows in cells.items():
            stable = [
                (x, y)
                for x, y in rows
                if x["reused"] == y["reused"]
                and (x["reply"], x["finish"], x["generated"])
                == (y["reply"], y["finish"], y["generated"])
            ]
            result = {
                "baseline": original,
                "candidate": candidate,
                "suite": suite,
                "group": label,
                "pairs": len(rows),
                "same_reuse": sum(x["reused"] == y["reused"] for x, y in rows),
                "same_reply": sum(
                    (x["reply"], x["finish"]) == (y["reply"], y["finish"])
                    for x, y in rows
                ),
                "matched": len(stable),
                "faster": sum(total([x]) > total([y]) for x, y in rows),
            }
            for arm, key in enumerate(("a", "b")):
                items = [z[arm] for z in rows]
                equal = [z[arm] for z in stable]
                metrics = {
                    "requests_s": round(total(items), 4),
                    "matched_s": round(total(equal), 4),
                    "rounds": int(sum(r["counts"]["drafts"] for r in items)),
                    "matched_rounds": int(sum(r["counts"]["drafts"] for r in equal)),
                    "output": sum(r["generated"] for r in items),
                    "stop": sum(r["finish"] == "stop" for r in items),
                    "exact": sum(
                        exact(r) if label == "edit" else r["correct"] for r in items
                    )
                    if label in ("edit", "lookup")
                    else "",
                    "tps": round(streaming(items), 2) if label != "lookup" else "",
                }
                result.update({f"{key}_{k}": v for k, v in metrics.items()})
            yield result
