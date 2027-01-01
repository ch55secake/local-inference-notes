"""Rebuild first text from the two clocks in an interactive file chat."""

import hashlib
import itertools
import json
import re
from functools import cache
from pathlib import Path

import check_client
import elapsed
import preload_trial
from report import require

HERE = Path(__file__).resolve().parent


@cache
def sample(size):
    text, _, _, first, _, _, follow = check_client.fixture(size)
    return hashlib.sha256(text.encode()).hexdigest(), (first, follow)


def preloaded(info):
    line = re.search(
        r"^File preload took ([0-9.]+) s, (\d+) input tokens, (\d+) reused, 1 token discarded\.$",
        info,
        re.MULTILINE,
    )
    if line:
        delay, tokens, hits = line.groups()
        return "completed", float(delay), int(tokens), int(hits)
    if "Skipped file preload because input was ready." in info:
        return "skipped", 0, 0, 0
    if "File preload failed" in info:
        return "failed", 0, 0, 0
    return "off", 0, 0, 0


def commands(folder):
    manifest = json.loads((HERE / "snapshots" / "manifests.json").read_text())[
        "focus-ready"
    ]
    require(
        (folder / "manifest.txt").read_text().strip() == manifest + "  SHA256SUMS",
        folder,
    )
    recorded = (
        json.loads(line) for line in (folder / "typing.jsonl").read_text().splitlines()
    )
    checks = elapsed.read_checks(folder / "client-gaps.txt", require)
    last = 0
    for spec, row, gate in zip(preload_trial.plan(), recorded, checks, strict=True):
        case = spec["case"]
        digest, answers = sample(spec["size"])
        require(
            all(row[k] == v for k, v in spec.items())
            and row["attachment"] == digest
            and row["case"] == gate.case
            and ("Preloading the file" in row["greeting"]) == (row["mode"] == "preload")
            and "Chat remembers" in row["greeting"]
            and len(row["turns"]) == 2,
            case,
        )
        require(
            last <= row["checked"] <= gate.start
            and gate.start + gate.seconds <= row["begin"] + 1e-5
            and row["begin"] <= row["ready"] <= row["turns"][0]["submit"]
            and row["turns"][0]["end"] <= row["turns"][1]["submit"]
            and row["turns"][1]["end"] <= row["exit"],
            case,
        )
        last = row["exit"]
        lag = row["turns"][0]["submit"] - row["ready"]
        require(spec["delay"] - 0.01 <= lag < spec["delay"] + 2, case)
        read, cold, volume, hit = preloaded(row["turns"][0]["log"])
        require((read == "off") == (row["mode"] == "plain"), case)
        if read == "completed":
            require(
                0 < cold <= row["exit"] - row["begin"] + 0.01 and 0 <= hit <= volume,
                case,
            )
        for turn, key, answer in zip(
            row["turns"], ("first", "follow"), answers, strict=True
        ):
            r = preload_trial.parse(turn["log"])
            duration = turn["end"] - turn["submit"]
            require(
                0 <= r["reused"] <= r["input"]
                and 0 <= r["token_ms"] <= r["text_ms"] <= 1000 * r["total_s"] + 1
                and r["total_s"] <= duration + 0.002
                and 0 < r["completion"] <= 24,
                case,
            )
            if key == "follow":
                require(preloaded(turn["log"])[0] == "off", case)
            else:
                require(r["input"] == row["size"] - 1, case)
                if read == "completed":
                    require(
                        hit == 0
                        and 0 < volume <= r["input"]
                        and r["reused"] <= volume
                        and cold <= lag + r["total_s"] + 0.035,
                        case,
                    )
                else:
                    require(r["reused"] == 0, case)
            yield {
                **spec,
                "turn": key,
                "preload": read,
                "preload_s": cold,
                "preload_input": volume,
                "preload_reuse": hit,
                "cooling_s": gate.seconds if gate.waits else 0,
                "check_s": round(row["begin"] - row["checked"], 5),
                "ready_ms": round(1000 * (row["ready"] - row["begin"]), 3),
                "typing_s": round(lag, 5),
                "launch_text_s": round(
                    turn["submit"] - row["begin"] + r["text_ms"] / 1000, 4
                ),
                "client_s": round(row["exit"] - row["begin"], 4),
                **r,
                "expected": answer,
                "exact": int(r["reply"] == answer and r["finish"] == "stop"),
            }


def pairs(rows):
    for i, g in itertools.groupby(rows, lambda r: r["pair"]):
        # Each child answers two questions before we launch the other child.
        group = list(g)
        for a, b in zip(group[:2], group[2:], strict=True):
            x, y = sorted((a, b), key=lambda r: r["mode"])
            require(
                x["mode"] == "plain"
                and y["mode"] == "preload"
                and x["salt"] != y["salt"]
                and all(x[k] == y[k] for k in ("size", "delay", "turn", "expected")),
                i,
            )
            yield {
                "pair": i,
                "size": x["size"],
                "delay": x["delay"],
                "turn": x["turn"],
                "first": a["mode"],
                "read": y["preload"],
                "preload_s": y["preload_s"],
                "preload_reuse": y["preload_reuse"],
                "same_reply": int(
                    (x["reply"], x["finish"]) == (y["reply"], y["finish"])
                ),
                **{
                    label + "_" + key: r[key]
                    for label, r in (("plain", x), ("preload", y))
                    for key in ("input", "reused", "text_ms", "launch_text_s", "exact")
                },
                "saved_after_submit_ms": x["text_ms"] - y["text_ms"],
                "saved_from_launch_s": round(
                    x["launch_text_s"] - y["launch_text_s"], 4
                ),
            }


def receipts(folder, rows):
    """Reconcile each request with the engine, including discarded reads."""

    def expected():
        for r in rows:
            if r["turn"] == "first" and r["preload"] == "completed":
                yield r, "read", r["preload_input"], r["preload_reuse"]
            yield r, r["turn"], r["input"], r["reused"]

    before = iter((folder / "states.check").read_text().splitlines())
    after = (folder / "paths.check").read_text().splitlines()
    for (row, stage, tokens, reuse), done in zip(expected(), after, strict=True):
        n, point, restored, active, refreshed = map(int, done.split())
        case = row["case"]
        require(n == tokens and 0 <= active <= 2 and refreshed >= 0, (case, stage))
        if stage == "follow":
            require(point == restored == 0, case)
            mask = moved = 0
        else:
            receipt = next(before, None)
            require(receipt is not None, (case, stage))
            flag, m, boundary, hit, mask, pages, prior, moved = map(
                int, receipt.split()
            )
            require(
                flag == 1
                and n == m
                and boundary == point
                and n - 2048 < point < n
                and point % 64 == 0
                and hit == reuse
                and mask in range(4)
                and 0 <= prior <= pages == (point - 1) // 576
                and 0 <= moved <= 4
                and (moved == 0 or (hit >= point and mask == 3 and prior == pages))
                and (restored == 0 or 0 <= point - restored < 1152),
                (case, stage),
            )
        yield {
            "case": case,
            "stage": stage,
            "inputs": n,
            "reused": reuse,
            "boundary": point,
            "mask": mask,
            "moved": moved,
            "restored": restored,
            "active": active,
            "refreshed": refreshed,
        }
    require(next(before, None) is None, "Extra file lookup")
