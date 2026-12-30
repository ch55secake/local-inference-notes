"""Build the projection tables from the verified single-stream traces."""

import argparse
from pathlib import Path

from clients import table
from copying import macro, number

HERE = Path(__file__).resolve().parent


def compact():
    data = {(r["group"], r["arm"]): r for r in table("dflash", "summary")}
    panels = {
        "writing": "Messages",
        "new-code": "New code",
        "functions": "Functions",
        "new-edits": "Edits",
        "checks": "Checks",
    }
    rate = []
    cost = []
    for r in table("dflash", "paired"):
        key = r["group"]
        row = panels[key]
        a, b = [data[key, r[s]] for s in ("control", "test")]
        assert a["requests"] == b["requests"] == r["pairs"]
        assert a["tokens"] == r["a_tokens"] and b["tokens"] == r["b_tokens"]
        lower = number(r, "tps_lo").replace("-", r"\textminus{}")
        rate.append(
            [
                row,
                r["pairs"],
                number(a, "tps"),
                number(b, "tps"),
                number(r, "tps_gain_pct").replace("-", r"\textminus{}"),
                f"[{lower}, {number(r, 'tps_hi')}]",
                r["same_ids"],
            ]
        )
        timings = []
        for d in (a, b):
            n = int(float(d["draft_steps"]))
            after = int(d["tokens"]) - int(d["requests"])
            assert abs(after / n - float(d["tokens_after_first_per_step"])) < 1e-5
            timings.append((n, after / n, (after / n) / float(d["stream_tps"]) * 1000))
        cost.append(
            [
                row,
                *[f"{t[0]:,}" for t in timings],
                *[f"{t[i]:.2f}" for i in (1, 2) for t in timings],
            ]
        )
    assert len(rate) == 5
    assert (
        data["writing", "full"]["stopped"] == "41"
        and data["writing", "output"]["stopped"] == "39"
    )
    return macro("DraftRates", rate) + macro("BlockCost", cost)


def targets():
    data = {(r["group"], r["setting"]): r for r in table("projection", "summary")}
    timings = []
    for key, setting in [
        ("tied@4", "Original 4"),
        ("sprint@4", "Sprint 4"),
        ("tied@6", "Original 6"),
        ("sprint@6", "Sprint 6"),
    ]:
        x = data["writing", key]
        check = data["checks", key]
        assert x["requests"] == "48" and check["requests"] == "60"
        timings.append(
            [
                setting,
                number(x, "tokens", 0),
                number(x, "seconds", 2),
                number(x, "tps"),
                number(x, "median_first_ms"),
                x["stopped"] + "/48",
                check["exact"] + "/60",
            ]
        )
    output = macro("TargetRates", timings)
    labels = {
        "all": "All",
        "writing": "Messages",
        "new-code": "New code",
        "new-edits": "Edits",
        "checks": "Checks",
    }

    def rate(r, column):
        v = float(r[column])
        return f"{v:.5f}" if v else r"\(<0.00001\)"

    diagnostics = []
    metrics = {
        (r["group"], r["position"]): r for r in table("projection", "diagnostics")
    }
    for panel in ("writing", "checks", "new-code", "new-edits", "all"):
        r, released, all_rows = [
            metrics[panel, stage] for stage in ("first", "delivered", "all-scored")
        ]
        assert r["rows"] == r["requests"] == released["requests"]
        assert (
            all_rows["different_top"]
            == released["different_top"]
            == r["different_top"]
            == "0"
        )
        diagnostics.append(
            [
                labels[panel],
                r["rows"],
                rate(r, "mean_tv_pct"),
                number(released, "rows", 0),
                rate(released, "mean_tv_pct"),
                released["over_one_pct"],
                rate(released, "max_tv_pct"),
            ]
        )
    return output + macro("ScoreChange", diagnostics)


def render():
    return compact() + targets()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "projections.tex")
    p.parse_args().out.write_text(render())
