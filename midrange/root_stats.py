"""Check file-priority audits against the exact conversations used at inference."""

from hashlib import sha256
from pathlib import Path
from statistics import median

from report import require

HERE = Path(__file__).resolve().parent
FILES = ("root49", "root65", "root49b", "root65b")


def read(folder, stem, rows):
    def entries(suffix):
        return iter((folder / (stem + suffix)).read_text().splitlines())

    digest = sha256((HERE / "root_trial.py").read_bytes()).hexdigest()
    require(
        list(entries(".check")) == [f"{digest}  ../probe/root_trial.py"], "driver hash"
    )
    states = entries(".before")
    active = entries(".after")
    for r in rows:
        arch = 49152 if "49" in stem else 65536
        require(r["size"] == arch and r["repeat"] == int(stem.endswith("b")), r["case"])
        point = mask = pages = intact = moved = None
        if "tail_tokens" in r:
            flag, n, point, hit, mask, pages, intact, moved = map(
                int, next(states).split()
            )
            require(
                (flag, n, hit) == (r["keep"], r["input_tokens"], r["reused"])
                and point == (n - r["tail_tokens"]) // 64 * 64
                and pages == (point - 1) // 576
                and 0 <= intact <= pages
                and mask in range(4)
                and 0 <= moved <= 4
                and (
                    not moved
                    or (flag and hit >= point and mask == 3 and intact == pages)
                ),
                r["case"],
            )
        found = alive = refreshed = None
        if r["keep"]:
            n, mark, found, alive, refreshed = map(int, next(active).split())
            require(
                n == r["input_tokens"]
                and mark == (point or 0)
                and (not found or (0 <= mark - found < 1152 and found % 64 == 0))
                and 0 <= alive <= 2
                and 0 <= refreshed <= 2 * (1 + 3 + 68608 // 576)
                and bool(alive) == bool(refreshed),
                r["case"],
            )
        yield {
            **r,
            "point": point,
            "mask": mask,
            "intact": intact,
            "pages": pages,
            "moved": moved,
            "found": found,
            "alive": alive,
            "refreshed": refreshed,
        }
    require(
        next(states, None) is None and next(active, None) is None,
        "trailing priority logs",
    )


def pairs(stem, rows, first, total):
    a, b = ([r for r in rows if r["keep"] == k] for k in (0, 1))
    for x, y in zip(a, b, strict=True):
        require(
            all(
                x[k] == y[k]
                for k in (
                    "size",
                    "kind",
                    "topic",
                    "mode",
                    "slot",
                    "position",
                    "point",
                    "expected",
                )
            ),
            x["case"],
        )
        if x["kind"] != "follow":
            require(x["sha256"] == y["sha256"], x["case"])
        out = {
            "sample": stem,
            "size": x["size"],
            "kind": x["kind"],
            "topic": x["topic"],
            "mode": x["mode"],
            "slot": x["slot"],
            "attached": x["point"],
            "keep_first": int(y["order"] == 0),
            "same_input": int(x["sha256"] == y["sha256"]),
            "same_reply": int((x["reply"], x["finish"]) == (y["reply"], y["finish"])),
            "file_found": y["found"],
            "paths": y["alive"],
            "refreshed": y["refreshed"],
        }
        for policy, r in (("usual", x), ("priority", y)):
            for field in (
                "input_tokens",
                "generated",
                "reused",
                "mask",
                "pages",
                "intact",
                "moved",
                "correct",
            ):
                out[policy + "_" + field] = r[field]
            out[policy + "_first_ms"] = round(first(r), 3)
            out[policy + "_seconds"] = round(total([r]), 6)
        yield out


def summary(paired):
    opened = [x for x in paired if x["kind"] == "load"]
    tasks = [x for x in paired if x["kind"] == "write"]
    next_turn = [x for x in paired if x["kind"] == "follow"]
    require((len(opened), len(tasks), len(next_turn)) == (2, 16, 16), "root pairs")
    for policy in ("usual", "priority"):

        def value(x, k, key=policy):
            return x[key + "_" + k]

        yield {
            "sample": tasks[0]["sample"],
            "size": tasks[0]["size"],
            "policy": policy,
            "first": int((policy == "priority") == bool(tasks[0]["keep_first"])),
            "missing_attention": sum(not (value(x, "mask") & 1) for x in tasks),
            "missing_state": sum(not (value(x, "mask") & 2) for x in tasks),
            "earlier_missing": sum(
                value(x, "intact") < value(x, "pages") for x in tasks
            ),
            "write_misses": sum(value(x, "reused") == 0 for x in tasks),
            "follow_misses": sum(value(x, "reused") == 0 for x in next_turn),
            "write_first_ms": round(median(value(x, "first_ms") for x in tasks), 2),
            "write_wait_s": round(sum(value(x, "first_ms") for x in tasks) / 1000, 6),
            "no_state_on_miss": sum(
                value(x, "reused") == 0 and not (value(x, "mask") & 2) for x in tasks
            ),
            "full_pages_on_miss": sum(
                value(x, "reused") == 0 and value(x, "intact") == value(x, "pages")
                for x in tasks
            ),
            "follow_first_ms": round(
                median(value(x, "first_ms") for x in next_turn), 2
            ),
            "opens_s": round(sum(value(x, "seconds") for x in opened), 6),
            "writes_s": round(sum(value(x, "seconds") for x in tasks), 6),
            "follow_s": round(sum(value(x, "seconds") for x in next_turn), 6),
            "total_s": round(sum(value(x, "seconds") for x in paired), 6),
            "written": sum(value(x, "generated") for x in tasks),
            "same_writing": sum(x["same_reply"] for x in tasks),
            "same_ticket": sum(x["same_reply"] for x in next_turn),
            "correct": sum(value(x, "correct") for x in next_turn),
        }


def tables(groups, folder, directory, csv_file, first, total):
    calls, results = [], []
    for stem in FILES:
        if ("roots", stem) not in groups:
            continue
        rows = list(read(folder / "roots", stem, groups["roots", stem]))
        items = list(pairs(stem, rows, first, total))
        calls.extend(items)
        results.extend(summary(items))
    if calls:
        csv_file(directory / "file_chat.csv", calls)
        csv_file(directory / "file_chat_summary.csv", results)
