"""Build one self-contained report using only measurements in results."""

import csv
import datetime as dt
import json

from review import DATA, HERE, inspect, traces


def curve(row):
    stats, _ = inspect(row)
    ticks = [[round(t, 2), n] for t, n in row["chunks"]]
    return {
        "tokens": stats["output_tokens"],
        "first": stats["visible_ms"],
        "max": stats["gap_max_ms"],
        "over": stats["gaps_over_100_ms"],
        "seconds": round(stats["elapsed_ms"] / 1000, 3),
        "faults": stats["api_faults"],
        "events": ticks,
        "run": stats["run"] + " · " + str(stats["idx"]),
    }


def compare(title, left, right, titles, note, focus):
    rows = []
    for a, b in zip(left, right, strict=True):
        for key in (
            "messages",
            "temperature",
            "seed",
            "reply",
            "generated",
            "limit",
            "finish",
        ):
            assert a[key] == b[key], key
        rows.append(
            {
                "prompt": a["messages"][0]["content"],
                "reply": a["reply"],
                "curves": [curve(x) for x in (a, b)],
            }
        )
    return {
        "title": title,
        "rows": rows,
        "titles": titles,
        "note": note,
        "focus": focus,
    }


def main():
    natural = traces(DATA / "glide1a.jsonl")
    stream = natural[2]

    # The timestamps on Rake and the client epoch are both in UTC.
    gpu = []
    for row in csv.reader((DATA / "glide1a.gpu").read_text().splitlines()):
        t = (
            dt.datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f")
            .replace(tzinfo=dt.timezone.utc)
            .timestamp()
            - stream["epoch"]
        )
        if 0 < t < stream["e2e_ms"] / 1000:
            gpu.append((t, int(row[1])))
    idle = max(t for t, value in gpu if value > 0)
    first_zero = next(t for t, value in gpu if t > idle and value == 0)
    n = stream["chunks"][-1][1] - stream["chunks"][-2][1]
    natural_note = (
        f"The GPU reported 0% utilization from the {first_zero:.1f} s sample onward. "
        f"The last {n} tokens reached the client together. The API process was waiting on disk. "
        "Both replies came from the same server before the fix, with other jobs running on Rake."
    )
    panels = [
        compare(
            "Busy host",
            [stream],
            [natural[3]],
            ["Stalled run", "Repeat"],
            natural_note,
            9,
        )
    ]
    for name, title, focus in (
        ("io0ba", "1 MiB/s", 5),
        ("io0aa", "2 MiB/s", 3),
        ("cap0aa", "Unrestricted reads", 3),
    ):
        other = name.replace("0", "2")
        if (
            not (DATA / (other + ".jsonl")).is_file()
            or not (DATA / (name + ".jsonl")).is_file()
        ):
            continue
        left = traces(DATA / (name + ".jsonl"))
        right = traces(DATA / (other + ".jsonl"))
        if name.startswith("io"):
            assert left[0]["limits"]["io.max"] == right[0]["limits"]["io.max"]
            note = f"Both test servers had a {title} read limit after startup. "
        else:
            note = "There was no read limit. "
        note += (
            "Both used a soft 6 GiB memory limit. The control could swap up to 1.5 GiB. "
            "Steady disabled swap for the server. Each pair returned identical text. "
            "The storage limits were only for testing."
        )
        panels.append(
            compare(title, left, right, ["Swap allowed", "Steady"], note, focus)
        )
    template = (HERE / "viewer.template").read_text()
    payload = json.dumps(panels, ensure_ascii=True, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (HERE / "compare.html").write_text(template.replace("@@ROWS@@", payload))


if __name__ == "__main__":
    main()
