"""Small, fixed spot checks. These do not establish quality on open-ended writing."""

import argparse
import json
import re
from pathlib import Path

from messages import request
from outside import EXAMPLES


def tests():
    for x in EXAMPLES:
        yield "copy", "Copy the next line exactly. Return only that line.\n" + x, x
    for x in [
        "Hold the east lift on level five at 13:45.",
        "One, two, three! Café. Time to go.",
        "The yellow pencil rolled under the green chair.",
        "Release 6.2.0 ships on Friday, April 15.",
    ]:
        yield (
            "case",
            "Convert the following line to uppercase. Give only the result.\n" + x,
            x.upper(),
        )
    for x in (
        "ruby, ivory, brown, plum, green, orange",
        "beech, spruce, pine, sycamore, birch",
        "cat, cattle, cater, catch, couch",
        "lentil, apple, almond, banana, rice, raisin",
    ):
        yield (
            "sort",
            "Alphabetise these words. Return just the sorted words separated by a comma and a space.\n"
            + x,
            ", ".join(sorted(x.split(", "))),
        )
    for x in ["ABBA-9302-pink", "A12-0az-Z29", "d5-D6-x0", "47-Canyon-R3"]:
        yield (
            "reverse",
            "Reverse the order of all characters in the next string, including punctuation. Output only the reversed string.\n"
            + x,
            x[::-1],
        )
    for numbers in [
        (21, 7, 18),
        (7, 27, 54),
        (31, 48, 11),
        (82, 54, 66),
        (73, 68, 55),
        (84, 12, 26),
    ]:
        a, b, c = numbers
        yield (
            "arithmetic",
            f"Calculate {a} * {b} + {c}. Respond with only the integer.",
            str(a * b + c),
        )
    for data in [
        ["fish", 8, "Kent"],
        ["bread", 7, "Oslo"],
        ["tomato", 17, "Bath"],
        ["pear", 21, "Durham"],
    ]:
        food, n, location = data
        msg = f"Return a JSON object with exactly three keys item (string), quantity (integer), location (string). Only the JSON object.\n{food} | {n} | {location}"
        yield "json", msg, {"item": food, "quantity": n, "location": location}


def check(output, target):
    if isinstance(target, dict):
        try:
            return json.loads(output) == target
        except ValueError:
            return False
    return output.strip() == target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("server")
    ap.add_argument("run")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]+", x) for x in (args.server, args.run))
    cfg = json.loads(Path(args.server + ".local").read_text())
    with Path(args.run + ".jsonl").open("x") as f:
        for temperature in (0.7,) if args.quick else (0.0, 0.7):
            good = 0
            for i, (task, text, target) in enumerate(tests()):
                turns = [{"role": "user", "content": text}]
                r = request(cfg, turns, temperature, 44201 + i, 96, quick=args.quick)
                ok = check(r["reply"], target) and r["finish"] == "stop"
                good += ok
                print(
                    json.dumps(
                        dict(
                            case=i,
                            task=task,
                            messages=turns,
                            target=target,
                            correct=ok,
                            **r,
                        )
                    ),
                    file=f,
                    flush=True,
                )
            print(args.run, temperature, good, "of", i + 1, flush=True)


if __name__ == "__main__":
    main()
