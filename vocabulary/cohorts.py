"""Secondary contrasts and censored-output checks. Retain all observations."""

import argparse
from collections import defaultdict
from pathlib import Path

import analyse
import stage

HERE = Path(__file__).resolve().parent


def data(folder):
    rows = analyse.capture(folder, list(stage.prompts()), analyse.answers())
    groups = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        arm = groups[r["group"]][r["setting"]]
        key = r["case"], r["rep"]
        assert key not in arm
        arm[key] = r
    return groups


def join(arms, a, b):
    left, right = arms[a], arms[b]
    assert left.keys() == right.keys()
    pairs = [(left[k], right[k]) for k in left]
    assert pairs and all(i["input_tokens"] == j["input_tokens"] for i, j in pairs)
    return pairs


def same(a, b):
    return a["reply"] == b["reply"] and a["finish"] == b["finish"]


def passed(r):
    return int(r["right"] is True)


def faults(r):
    return sum(
        v for k, v in r["proc"].items() if k.endswith(("majflt", "major_faults"))
    )


def describe(pairs):
    left, right = zip(*pairs, strict=True)
    a, ta, _, _ = analyse.pooled(left)
    b, tb, _, _ = analyse.pooled(right)
    score = all(i["right"] is not None and j["right"] is not None for i, j in pairs)
    raw = all("ids" in i for i in left + right)
    return {
        "pairs": len(pairs),
        "prompts": len({r["case"] for r in left}),
        "same_text": sum(same(i, j) for i, j in pairs),
        "same_ids": sum(i["ids"] == j["ids"] for i, j in pairs) if raw else None,
        "a_exact": sum(map(passed, left)) if score else None,
        "b_exact": sum(map(passed, right)) if score else None,
        "regressions": sum(passed(i) > passed(j) for i, j in pairs) if score else None,
        "recoveries": sum(passed(i) < passed(j) for i, j in pairs) if score else None,
        "a_tokens": a,
        "b_tokens": b,
        "a_s": ta / 1000,
        "b_s": tb / 1000,
        "a_tps": 1000 * a / ta,
        "b_tps": 1000 * b / tb,
        "sooner": sum(j["e2e_ms"] < i["e2e_ms"] for i, j in pairs),
        "time_saved_pct": 100 * (1 - tb / ta),
        "a_major": sum(map(faults, left)),
        "b_major": sum(map(faults, right)),
    }


def slices(pairs):
    yield "all", pairs
    for label, fn in [
        ("both-stopped", lambda a, b: a["finish"] == b["finish"] == "stop"),
        ("either-capped", lambda a, b: "length" in (a["finish"], b["finish"])),
        ("same-answers", same),
        ("no-major", lambda a, b: faults(a) + faults(b) == 0),
        ("both-exact", lambda a, b: passed(a) and passed(b)),
    ]:
        selected = [(a, b) for a, b in pairs if fn(a, b)]
        if selected and len(selected) < len(pairs):
            yield label, selected
    if len({r["rep"] for r, _ in pairs}) > 1:
        for rep in sorted({r["rep"] for r, _ in pairs}):
            yield f"pass-{rep + 1}", [(a, b) for a, b in pairs if a["rep"] == rep]


def contrasts(arms):
    control = "english@4" if "english@4" in arms else next(iter(arms))
    for option in arms:
        if option != control:
            yield control, option, False
    for a, b in [
        ("english@6", "english+input@6"),
        ("english@6", "english+input@8"),
        ("english+input@6", "english+input@8"),
        ("output@4", "output+input@4"),
    ]:
        if a in arms and b in arms and a != control:
            yield a, b, True


def main(out):
    subsets, extra = [], []
    for f in sorted(analyse.DATA.iterdir()):
        if not (f / "result.jsonl").is_file():
            continue
        for group, arms in data(f).items():
            for a, b, additional in contrasts(arms):
                desc = {"run": f.name, "group": group, "control": a, "test": b}
                pairs = join(arms, a, b)
                for label, section in slices(pairs):
                    subsets.append({**desc, "subset": label, **describe(section)})
                if additional:
                    left, right = zip(*pairs, strict=True)
                    extra.append({**desc, **analyse.matched(left, right)})
    analyse.write(out / "cohorts.csv", subsets)
    if extra:
        analyse.write(out / "secondary.csv", extra)
    print(f"{len(subsets)} comparison subsets, {len(extra)} additional contrasts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    main(p.parse_args().out)
