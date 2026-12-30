"""Measure long copy blocks and test whether their gain transfers across languages."""

import argparse
from itertools import combinations
from pathlib import Path

import deck
import factors
import followup
import head_results
import stability
import wide

HERE = Path(__file__).resolve().parent
DATA = HERE / "wide"


def controls(rows, labels, out):
    """Additional checks after seeing the two within-engine comparisons."""

    def index(records, arm):
        selected = [r for r in records if r["setting"] == arm]
        pairs = {(r["case"], r["rep"]): r for r in selected}
        assert len(pairs) == len(selected)
        return pairs

    aggregates = []
    for arm in labels:
        cohort = index(rows, arm)
        assert len(cohort) == 128
        aggregates.append({"setting": arm, **followup.summary(cohort)})
    deck.analyse.write(out / "wide_aggregate.csv", aggregates)
    prior = head_results.load()[0]
    changes = []
    for arm in ("native@15", "weighted@15"):
        current = index(rows, arm)
        for key, before in index(prior, arm).items():
            after = current[key]
            assert before["seed"] == after["seed"]
            changes.append(
                stability.compare(
                    dict(before, setting="original/" + arm),
                    dict(after, setting="wide/" + arm),
                )
            )
    assert len(changes) == 192
    deck.analyse.write(out / "wide_cross.csv", changes)


def run(folder, out):
    rows, labels = head_results.run(out, folder, None, wide, "wide_")
    controls(rows, labels, out)
    for_language = {}
    for row in wide.transfer.load()[0]:
        for_language[row["case"]] = (
            "Go" if row["prompt"].startswith("func ") else "JavaScript"
        )
    arms = followup.groups(rows)["transfer"]
    pairs = []
    counts = []
    for language in ("Go", "JavaScript"):
        choose = {
            label: {
                key: r
                for key, r in arms[label].items()
                if for_language[key[0]] == language
            }
            for label in labels
        }
        for label in labels:
            obs = choose[label]
            assert len(obs) == 16
            counts.append(
                {"language": language, "setting": label, **followup.summary(obs)}
            )
        for a, b in combinations(labels, 2):
            info, _ = followup.paired(choose[a], choose[b])
            pairs.append({"language": language, "control": a, "test": b, **info})
    f = list(factors.describe(rows, labels))
    deck.analyse.write(out / "wide_factors.csv", f)
    deck.analyse.write(out / "wide_language.csv", counts)
    deck.analyse.write(out / "wide_language_pairs.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=HERE)
    a = p.parse_args()
    run(a.data, a.out)
