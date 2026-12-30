"""Check paired request records and rebuild the tables without torch, vLLM or weights."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import pairwise
from math import ceil, isfinite
from pathlib import Path
from random import Random
from statistics import median

from engine import plan, unpack
from screen import ARCHIVE
from stage import prompts

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SEED = 721459


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def target(item):
    if "changes" not in item:
        return None
    text = item["prompt"].rsplit("\n\n", 1)[0]
    for old, new in item["changes"]:
        if text.count(old) != 1:
            raise ValueError(item["case"])
        text = text.replace(old, new)
    return text


def answers():
    expected = {}
    for item in prompts():
        if "changes" in item:
            expected[item["case"]] = target(item)
    for name in ("xpatches", "xconfirm", "position", "checks"):
        for r in read(
            ARCHIVE
            / "stride/data"
            / (name + (".trace" if name == "position" else ".jsonl"))
        ):
            if r["k"] == 4 and (name != "position" or r["suite"] == "placement-last"):
                expected[name + "-" + r["case"]] = r["expected"]
    return expected


def correct(row, expected):
    if row["case"] not in expected:
        return None
    ref = expected[row["case"]]
    if row["finish"] != "stop":
        return False
    if isinstance(ref, dict):
        try:
            return json.loads(row["reply"]) == ref
        except json.JSONDecodeError:
            return False
    return row["reply"].strip() == ref


def q(values, frac):
    assert 0 < frac <= 1 and values
    return sorted(values)[ceil(frac * len(values)) - 1]


def pooled(rows):
    ntok = sum(r["generated"] for r in rows)
    wall = sum(r["e2e_ms"] for r in rows)
    after = sum(r["generated"] - r["chunks"][0][1] for r in rows)
    stream = sum(r["chunks"][-1][0] - r["chunks"][0][0] for r in rows)
    return ntok, wall, after, stream


def validate(r, item, *, single=False):
    assert r["digest"] == hashlib.sha256(item["prompt"].encode()).hexdigest()
    assert all(r[k] == item[k] for k in ("case", "group", "seed", "temperature"))
    assert (
        r["generated"] > 0
        and r.get("cap", r.get("limit")) == item["cap"] >= r["generated"]
    )
    assert not r.get("quick") and not r.get("cached") and r.get("isolated", True)
    assert r["finish"] in ("length", "stop")
    assert r["finish"] != "length" or r["generated"] == item["cap"]
    assert (
        r["chunks"][0][0] == r["first_token_ms"]
        and r["chunks"][-1][1] == r["generated"]
    )
    assert r["visible_chunks_ms"][0] == r["visible_ms"] and r["reply"].strip()
    assert all(
        0 < x[0] <= y[0] <= r["e2e_ms"] and x[1] < y[1]
        for x, y in pairwise(r["chunks"])
    )
    assert all(0 < x <= y <= r["e2e_ms"] for x, y in pairwise(r["visible_chunks_ms"]))
    assert 0 < r["first_token_ms"] <= r["visible_ms"] <= r["e2e_ms"]
    assert all(isfinite(r[k]) for k in ("e2e_ms", "visible_ms", "epoch"))
    d = r["counts"]
    if d.get("drafts"):
        assert d["draft_tokens"] == r["k"] * d["drafts"]
        assert d.get("verified_tokens", d["draft_tokens"]) == d["draft_tokens"]
        assert 0 <= d["accepted_tokens"] <= d["draft_tokens"]
    if "ids" in r:
        assert len(r["ids"]) == r["generated"]
        assert all(type(t) is int and 0 <= t < 248320 for t in r["ids"])
        if "prompt_tokens" in item:
            assert r["input_tokens"] == item["prompt_tokens"] == r["reference_input"]
        if single:
            assert r["k"] == 0 and d.get("draft_tokens", 0) == 0
            assert len(r["chunks"]) == r["generated"]
        else:
            assert d.get("drafts", 0) == len(r["chunks"]) - 1
        assert r["chunks"][0][1] == 1
        assert r["proc"]["swap_bytes"] == 0
        assert all(
            0 <= r[k] <= r["first_token_ms"] for k in ("render_ms", "prepare_ms")
        )
        if "reference" in item:
            assert r["matches_reference"] == (
                hashlib.sha256(r["reply"].encode()).hexdigest() == item["reference"]
            )
    else:
        assert r["params"] == {"vllm_xargs": {"rake_steps": r["k"]}}


def protocol(path, deck):
    if path.name.startswith("installed"):
        for i, item in enumerate(t for t in deck if t["group"].startswith("new-")):
            ks = (
                ([4, 6] if i % 2 == 0 else [6, 4])
                if item["group"] == "new-edits"
                else [4]
            )
            if path.name == "installed-reverse":
                if item["group"] != "new-edits":
                    continue
                ks.reverse()
            for idx, k in enumerate(ks):
                yield item, k, "english", 0, idx
    else:
        meta = json.loads((path / "experiment.json").read_text())
        assert (
            meta["verifier"] == "block"
            and meta["serial"]
            and meta["draft_temperature_scale"] == 0.8
        )
        if "captured_widths" in meta:
            distinct = sorted(
                {unpack(label, meta["width"])[1] for label in meta["arms"]},
                reverse=True,
            )
            assert meta["captured_widths"] == distinct
            assert meta["max_num_seqs"] == len(distinct)
        for item, arms, rep in plan(
            deck, meta["groups"], meta["arms"], meta["repeats"]
        ):
            for ordinal, label in enumerate(arms):
                arm, k = unpack(label, meta["width"])
                yield item, k, arm, rep, ordinal


def capture(path, deck, expected):
    rows = read(path / "result.jsonl")
    if path.name.startswith("installed"):
        n_warm = 5 if path.name == "installed-reverse" else 3
        assert [r["group"] for r in rows[:n_warm]] == ["prime"] * n_warm
        rows = rows[n_warm:]
    for row, (item, k, arm, rep, ord_) in zip(rows, protocol(path, deck), strict=True):
        validate(row, item)
        assert (
            row["k"] == k
            and row.get("arm", arm) == arm
            and row["ordinal"] == ord_
            and row.get("rep", 0) == rep
        )
        row.update(arm=arm, rep=rep, right=correct(row, expected), setting=f"{arm}@{k}")
    assert all(
        a["epoch"] + a["e2e_ms"] / 1000 < b["epoch"] + 0.01 for a, b in pairwise(rows)
    )
    return rows


def summary(rows):
    n, t, after, stream = pooled(rows)
    visible = [r["visible_ms"] for r in rows]
    gaps = [b - a for r in rows for a, b in pairwise(r["visible_chunks_ms"])]
    counts = all("drafts" in r["counts"] for r in rows)
    steps = sum(r["counts"].get("drafts", 0) for r in rows)
    total = sum(r["counts"].get("draft_tokens", 0) for r in rows)
    accepted = sum(r["counts"].get("accepted_tokens", 0) for r in rows)
    passed = (
        sum(r["right"] is True for r in rows)
        if all(r["right"] is not None for r in rows)
        else None
    )
    return {
        "requests": len(rows),
        "stopped": sum(r["finish"] == "stop" for r in rows),
        "exact": passed,
        "passed_per_min": passed * 60000 / t if passed is not None else None,
        "tokens": n,
        "seconds": t / 1000,
        "tps": 1000 * n / t,
        "stream_tps": 1000 * after / stream if stream else None,
        "median_first_token_ms": median(r["first_token_ms"] for r in rows),
        "median_first_ms": median(visible),
        "p95_first_ms": q(visible, 0.95),
        "max_first_ms": max(visible),
        "median_prepare_ms": median(r["prepare_ms"] for r in rows)
        if "prepare_ms" in rows[0]
        else None,
        "median_gap_ms": median(gaps) if gaps else None,
        "p95_gap_ms": q(gaps, 0.95) if gaps else None,
        "max_gap_ms": max(gaps, default=None),
        "over_100": sum(g > 100 for g in gaps),
        "io_s": sum(
            r["proc"].get("io_stall_us", r["proc"].get("io_us", 0)) for r in rows
        )
        / 1e6,
        "major_faults": sum(
            v
            for r in rows
            for k, v in r["proc"].items()
            if k.endswith(("majflt", "major_faults"))
        ),
        "same_reference": sum(r.get("matches_reference") is True for r in rows)
        if rows[0].get("matches_reference") is not None
        else None,
        "draft_steps": steps if counts else None,
        "tokens_per_step": n / steps if steps else None,
        "accepted_pct": 100 * accepted / total if total else None,
    }


def ci(pairs, rounds=10000):
    """Resample entire prompts, with all repetitions and both arms together."""
    clustered = defaultdict(list)
    for a, b in pairs:
        clustered[a["case"]].append((a, b))
    values = []
    for block in clustered.values():
        x, y = zip(*block, strict=True)
        values.append(pooled(x) + pooled(y))
    rng = Random(SEED)
    samples = [[], [], []]
    for _ in range(rounds):
        n, t, a, b, m, s, c, d = map(
            sum, zip(*rng.choices(values, k=len(values)), strict=True)
        )
        for col, num in zip(
            samples,
            (m * t / (n * s) - 1, c * b / (a * d) - 1 if a * d > 0 else 0, 1 - s / t),
            strict=True,
        ):
            col.append(100 * num)
    return [(q(col, 0.025), q(col, 0.975)) for col in samples]


def matched(a, b):
    def collect(rows):
        return {(r["case"], r["rep"]): r for r in rows}

    x, y = collect(a), collect(b)
    assert x.keys() == y.keys() and len(x) == len(a) == len(b)
    pairs = [(x[i], y[i]) for i in x]
    assert all(r["input_tokens"] == s["input_tokens"] for r, s in pairs)
    same = [
        (r, s)
        for r, s in pairs
        if r["reply"] == s["reply"] and r["finish"] == s["finish"]
    ]
    n, t, na, ta = pooled(a)
    m, s, nb, tb = pooled(b)
    (lo, hi), (sl, sh), (tl, th) = ci(pairs)
    return {
        "pairs": len(pairs),
        "same": len(same),
        "sooner": sum(i["e2e_ms"] > j["e2e_ms"] for i, j in pairs),
        "same_a_s": sum(i["e2e_ms"] for i, _ in same) / 1000,
        "same_b_s": sum(j["e2e_ms"] for _, j in same) / 1000,
        "time_saved_pct": 100 * (1 - s / t),
        "save_lo": tl,
        "save_hi": th,
        "tps_gain_pct": 100 * (m * t / (n * s) - 1),
        "tps_lo": lo,
        "tps_hi": hi,
        "stream_gain_pct": 100 * (nb * ta / (na * tb) - 1),
        "stream_lo": sl,
        "stream_hi": sh,
    }


def write(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow(
                {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
            )


def analyse(out):
    deck = list(prompts())
    expected = answers()
    assert (
        len(deck) == len({r["case"] for r in deck}) == len({r["prompt"] for r in deck})
    )
    results, comparisons = [], []
    for folder in sorted(DATA.iterdir()):
        if not folder.is_dir() or not (folder / "result.jsonl").exists():
            continue
        data = capture(folder, deck, expected)
        groups = defaultdict(lambda: defaultdict(list))
        for r in data:
            groups[r["group"]][r["setting"]].append(r)
        for group, arms in groups.items():
            baseline = "english@4" if "english@4" in arms else next(iter(arms))
            for label, records in arms.items():
                desc = {"run": folder.name, "group": group, "setting": label}
                results.append({**desc, **summary(records)})
                if label != baseline:
                    comparisons.append(
                        {
                            **desc,
                            "control": baseline,
                            **matched(arms[baseline], records),
                        }
                    )
        print(
            f"{folder.name}: {len(data)} validated requests. {dict(Counter(r['group'] for r in data))}"
        )
    write(out / "summary.csv", results)
    if comparisons:
        write(out / "paired.csv", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    analyse(args.out)
