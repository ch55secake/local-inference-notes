"""Cross-check the cache experiment, the installed commands and the first report."""

import argparse
import json
import re
from collections import Counter

from review import DATA, ROOT, emit, generated, lines, read_all, seconds, stream


def diagnostic(groups):
    observed = json.loads((DATA / "observed.json").read_text())
    live = (DATA / "initial.txt").read_text()

    def metric(name):
        m = re.findall("^vllm:" + name + r" (\S+)$", live, re.MULTILINE)
        assert len(m) == 1, name
        return float(m[0])

    assert len(observed) == metric("time_to_first_token_seconds_count") == 5
    assert (
        sum(r["generated"] for r in observed)
        == metric("request_generation_tokens_sum")
        == 6530
    )
    assert (
        abs(
            sum(r["seconds"] for r in observed)
            - metric("e2e_request_latency_seconds_sum")
        )
        < 0.1
    )
    assert (
        abs(
            sum(r["first_text_ms"] / 1000 for r in observed)
            - metric("time_to_first_token_seconds_sum")
        )
        < 0.1
    )
    original = groups["fiveold", "q"]
    assert [(r["case"], r["generated"], r["finish"]) for r in observed] == [
        (r["case"], r["generated"], r["finish"]) for r in original
    ]
    assert metric("request_prompt_tokens_sum") == sum(
        r["input_tokens"] for r in original
    )
    print(
        "Recorded first-token total, prefill and queue in seconds",
        *[
            round(metric(k + "_seconds_sum"), 6)
            for k in (
                "time_to_first_token",
                "request_prefill_time",
                "request_queue_time",
            )
        ],
    )
    print(
        "First request including wait",
        round(observed[0]["generated"] / observed[0]["seconds"], 2),
        "tokens/s",
    )
    assert len(groups["idle", "b"]) == 2


def cold():
    files = [
        json.loads((DATA / name).read_text())
        for name in ("weomit.report", "weready.report", "weafter.report")
    ]
    withheld, ready, after = files
    assert after["time"] > ready["time"] > withheld["time"]
    assert after["groups"] == ready["groups"]
    counts = Counter(
        x["kernel"] for x in ready["groups"] if x["kernel"] in withheld["dropped"]
    )
    assert len(ready["groups"]) == withheld["retained"] + sum(counts.values())
    assert sum(counts.values()) > 0
    out = [
        {"kernel": k, "withheld": v, "at_ready": counts[k], "added_after_ready": 0}
        for k, v in sorted(Counter(withheld["dropped"]).items())
    ]
    emit("compile.csv", out)
    rows = lines(DATA / "westart.cli")
    assert len(rows) == 8
    print(
        "Cold run",
        len(withheld["dropped"]),
        "withheld,",
        sum(counts.values()),
        "rebuilt by readiness. First text",
        min(x["visible_ms"] for x in rows),
        "to",
        max(x["visible_ms"] for x in rows),
        "ms.",
    )


def switches(name):
    rows = lines(DATA / (name + ".trace"))
    assert len(rows) == 12
    seen = {}
    for r in rows:
        assert seen.setdefault(r["case"], r["reply"]) == r["reply"]
    assert seen["quickTrue"] != seen["quickFalse"]
    assert seen["draftTrue"] != seen["writeFalse"]
    assert {r["quick"] for r in rows if r["case"] == "greedy"} == {False, True}
    print("Mode switching passed on", name)


def pair(groups, source, other, mode):
    left = groups[source, mode]
    right = groups[other, mode]
    assert len(left) == len(right) > 0
    pairs = list(zip(left, right, strict=True))
    assert all(
        (a["case"], a["prompt"], a["limit"], a["seed"])
        == (b["case"], b["prompt"], b["limit"], b["seed"])
        for a, b in pairs
    )
    equal = [(a, b) for a, b in pairs if a["reply"] == b["reply"]]
    print(
        source,
        other,
        mode,
        "rates",
        *[round(generated(g) / seconds(g), 2) for g in (left, right)],
        "streaming",
        *[round(stream(g), 2) for g in (left, right)],
        "identical",
        len(equal),
        "of",
        len(left),
    )
    if equal:
        secs = [seconds([e[i] for e in equal]) for i in (0, 1)]
        print(
            "Time in seconds for those pairs",
            *(round(s, 3) for s in secs),
            "change",
            round((secs[0] / secs[1] - 1) * 100, 2),
            "%",
        )


def installed(groups, tag, opts):
    for suite, n, flags in opts:
        for flag in flags:
            assert len(groups[tag + suite, flag]) == n, (tag, suite, flag)
    rows = lines(DATA / (tag + "start.cli"))
    warm = json.loads((DATA / (tag + ".warm")).read_text())
    assert len(warm["probes"]) == len(rows) == 8
    assert all(r["tokens"] == 12 for r in warm["probes"])
    assert sum(r["elapsed_ms"] for r in warm["probes"]) <= warm["warm_s"] * 1000 + 1
    assert rows[0]["flags"] == ["--quick"]
    if tag + "five" in {k[0] for k in groups}:
        ref = groups[tag + "five", "v"][0]
        assert (
            rows[0]["reply"] == ref["reply"]
            and rows[0]["generated"] == ref["generated"]
        )
    switches(tag)


def client_timings():
    from statistics import median

    new = lines(DATA / "wzwall.report")
    opened = lines(DATA / "wzinteractive.report")
    assert len(new) == 5 and len(opened) == 9
    for flags in ([], ["--quick"], ["--quick", "--raw"]):
        a = [r for r in new if r["flags"] == flags]
        b = [r for r in opened if r["flags"] == flags]
        assert len({r["reply"] for r in a + b}) == 1 and len(b) == 3
        print(
            flags or "normal",
            "new and open client first text, ms",
            *[round(median(x["first_wall_ms"] for x in g), 1) for g in [a, b]],
        )
    early = lines(DATA / "wxstart.cli")[0]
    assert (
        "Including this wait" in early["stderr"]
        and early["wall_s"] > early["seconds"] + 1
    )
    idle = json.loads((DATA / "wsidle.report").read_text())
    assert idle["between_s"] >= 120
    print("Idle interval", round(idle["between_s"], 2))
    for r in lines(DATA / "wsstart.cli"):
        other = next(x for x in lines(DATA / "wzstart.cli") if x["case"] == r["case"])
        assert r["flags"] == other["flags"] and r["reply"] == other["reply"], r["case"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="Require the complete installed comparison"
    )
    args = parser.parse_args()
    groups = read_all()
    diagnostic(groups)
    cold()
    pair(groups, "wbstrict", "wcstrict", "b")
    pair(groups, "wbfix", "wcfix", "g")
    for mode in "bq":
        pair(groups, "wbshort", "wcshort", mode)
    assert (ROOT / "install/swift/rake_swift/SOURCES.md").read_bytes() == (
        ROOT / "SOURCES.md"
    ).read_bytes()
    if args.full:
        common = [
            ("fix", 6, "g"),
            ("strict", 18, "bqv"),
            ("blind", 12, "bqv"),
            ("checks", 30, "gbqv"),
        ]
        installed(groups, "ws", common + [("five", 5, "vqbi"), ("fresh", 12, "v")])
        installed(groups, "wx", common + [("five", 5, "v")])
        installed(
            groups,
            "wy",
            [("short", 4, "bvq"), ("tail", 2, "v"), ("checks", 30, "gbvq")],
        )
        status = (DATA / "wyready.txt").read_text()
        assert "I/O stalls since launch" in status and "wy is ready." in status
        assert "wy is loading." in (DATA / "wyloading.txt").read_text()
        for row in groups["wytail", "v"]:
            baseline = next(
                x for x in groups["wzfive", "v"] if x["case"] == row["case"]
            )
            assert (row["prompt"], row["seed"], row["limit"], row["generated"]) == (
                baseline["prompt"],
                baseline["seed"],
                baseline["limit"],
                baseline["generated"],
            )
        for key in ("strict", "blind"):
            for mode in "bqv":
                pair(groups, "ws" + key, "wx" + key, mode)
        client_timings()
        installed(groups, "wz", [("five", 5, "qv")])
        for mode in "qv":
            pair(groups, "wzfive", "wsfive", mode)
            assert [row["reply"] for row in groups["wsfive", mode]] == [
                row["reply"] for row in groups["wzfive", mode]
            ]
        assert lines(DATA / "wz.startup")[-1]["io"] > 0
        assert len(lines(DATA / "wzdisk.report")) > 1
        idle = lines(DATA / "wsidle.cli")
        assert idle[0]["reply"] == idle[1]["reply"]
        print("After idle", idle[0]["visible_ms"], "ms")
    state = json.loads((DATA / "cache-report.json").read_text())
    assert (
        state["canonical"]
        and state["repaired"] == sum(state["repaired_kernels"].values()) == 11
    )
    print("Cross-checks passed.")


if __name__ == "__main__":
    main()
