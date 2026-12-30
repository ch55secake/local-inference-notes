"""Local measurements for chat. Stop if another user is active."""

import argparse
import json
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import median

from sample import prompts as original
from track import read_config, take

FIVE = [
    "Write me a " + a + " essay about cheese"
    for a in [
        "short",
        "long",
        "really long",
        "really really long",
        "really really really long",
    ]
]
NEW = [
    "Write me a really really long essay about the piano",
    "Write me a long essay about weather forecasting",
    "Write me a really really really long essay about trains",
    "Write me a really long essay about the history of the public library",
    "In 250 words explain why I can see the Moon during the day.",
    "Explain how a bridge can sway in the wind but stay standing. Write for a curious teenager in under 150 words.",
    "Write three paragraphs about the way people find their way in an unfamiliar city. Give concrete examples.",
    "Write a two-sentence note to a friend to ask if they can water my tomatoes while I'm away next week.",
    "Invite the neighbours to the courtyard for coffee on Saturday morning. Ask them to bring their own mug. Start with Hi everyone.",
    "Suggest a title and write a short story about an astronomer who has never seen the night sky.",
    "Give me an opening paragraph for a magazine article on the last lighthouse keeper on a remote island.",
    "Draft a short email confirming we received sixty blue mugs and six were damaged on arrival. Ask for replacements by Friday.",
]
BLIND = [
    "Write a short essay about coffee.",
    "Write me a short essay about why humans like stories.",
    "Write me a short essay about stained glass.",
    "Write a long essay about the history of timekeeping.",
    "Write me a really really long essay about the ocean currents.",
    "Write me a really really really long essay about the history of textiles.",
    "Tell Eve the tyre is fixed and I can collect her at half past five. Write a casual text, no sign-off.",
    "Reply to a colleague in two sentences. Accept the invitation to present on Monday and ask for an HDMI adapter.",
    "Write a short polite email to a hotel asking to move an existing booking from 13 May to 20 May for the same two people. Ask for the price difference.",
    "A town library has to close early on Wednesday for a fuse replacement. Write a clear 70-word notice. Include opening time 9 am and closing time 2 pm.",
    "In 180 words, explain the relationship between an iris, a pupil, and a camera aperture to a film student.",
    "Write the first scene of a short story about a piano tuner on a ship. Make something unexpected happen at the end of the scene.",
]
MODES = {
    "q": (True, 0.7, None),
    "b": (False, 0.7, None),
    "g": (False, 0.0, None),
    "f": (False, 1.0, {"top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}),
    "j": (True, 0.7, {"top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}),
    "k": (True, 0.7, {"top_p": 0.95, "top_k": 20, "presence_penalty": 1.0}),
    "l": (True, 0.7, {"top_k": 20, "presence_penalty": 1.0}),
    "m": (True, 0.7, {"repetition_penalty": 1.08}),
    "n": (True, 0.7, {"presence_penalty": 1.0}),
    "o": (True, 0.7, {"top_p": 0.8, "top_k": 20}),
    "a": (True, 0.7, {"top_k": 20}),
    "c": (True, 0.7, {"top_k": 40}),
    "d": (True, 0.7, {"top_k": 40, "repetition_penalty": 1.08}),
    "e": (True, 0.7, {"top_k": 40, "repetition_penalty": 1.12}),
    "h": (True, 0.7, {"top_k": 40, "presence_penalty": 0.5}),
    "w": (True, 0.7, {"top_k": 20, "repetition_penalty": 1.12}),
    "2": (True, 0.7, {"top_k": 20, "repetition_penalty": 1.04}),
    "3": (True, 0.7, {"top_k": 40, "repetition_penalty": 1.04}),
    "4": (True, 0.7, {"top_k": 20, "repetition_penalty": 1.06}),
    "5": (True, 0.7, {"top_k": 40, "repetition_penalty": 1.06}),
    "6": (True, 0.7, {"top_k": 20, "presence_penalty": 0.7}),
    "7": (True, 0.7, {"top_k": 40, "presence_penalty": 0.7}),
    "v": (True, 0.7, {"top_k": 20, "repetition_penalty": 1.08}),
    "x": (True, 0.7, {"top_k": 20, "presence_penalty": 0.5}),
    "y": (True, 0.7, {"repetition_penalty": 1.12}),
    "z": (True, 0.7, {"top_p": 0.95, "top_k": 20}),
    "i": (False, 0.7, {"top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}),
    "r": (False, 0.7, {"repetition_penalty": 1.08}),
    "p": (False, 0.7, {"presence_penalty": 1.0}),
    "t": (False, 1.0, None),
    "u": (True, 1.0, None),
}


def suite(key):
    if key in ("five", "last", "seed"):
        for i, p in enumerate(FIVE):
            if key == "last" and i < 3:
                continue
            yield "cheese-" + str(i), p, 359 if key != "seed" else 14693 + i, 1536
    elif key == "blind":
        for i, p in enumerate(BLIND):
            yield "blind-" + str(i + 1), p, 32001 + i, 1536
    elif key == "new":
        for i, p in enumerate(NEW):
            yield "new-" + str(i + 1), p, 1781 + i, 1536
    elif key == "short":
        for i, p in enumerate(
            [
                FIVE[0],
                "Write me a short essay about chocolate",
                "Write me a short essay about spices",
                "Write me a short essay about maps",
            ]
        ):
            yield str(i + 1), p, 359, 1536
    elif key == "longcap":
        for i, p in enumerate(FIVE[1:]):
            yield "long-" + str(i + 1), p, 359, 3584
    else:
        for label, text, _, seed, lim in original(
            {"final": "unseen", "sweep": "fixed", "pilot": "fresh"}[key]
        ):
            yield label, text, seed, lim


def repeated(text, n=12):
    words = re.findall(r"\w+", text.casefold())
    grams = Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    count = grams.total()
    return round(1 - len(grams) / count, 5) if grams else 0, max(
        grams.values(), default=0
    )


def run(host, root, key, modes, limit=None):
    trials = []
    with Path(root + ".jsonl").open("x") as out:
        for idx, (label, text, seed, cap) in enumerate(suite(key)):
            for mode in modes[idx % len(modes) :] + modes[: idx % len(modes)]:
                quick, temp, params = MODES[mode]
                x = take(
                    host,
                    mode + "-" + label,
                    text,
                    temp,
                    seed,
                    limit or cap,
                    quick,
                    params,
                )
                dup, high = repeated(x["reply"])
                x.update(
                    suite=key,
                    case=label,
                    mode=mode,
                    dup12=dup,
                    repeats=high,
                    max_gap_ms=max(
                        (b - a for a, b in pairwise(x["visible_chunks_ms"])), default=0
                    ),
                )
                print(json.dumps(x), file=out, flush=True)
                trials.append(x)
                print(f"{label} {mode} repeated {dup:.1%} max {high}", flush=True)
                if not x["isolated"]:
                    raise RuntimeError("Another request was running.")
    for mode in modes:
        g = [z for z in trials if z["mode"] == mode]
        tokens = sum(r["generated"] for r in g)
        sec = sum(r["e2e_ms"] for r in g) / 1000
        ttf = median(r["visible_ms"] for r in g)
        print(
            root,
            mode,
            tokens,
            round(sec, 3),
            "s",
            round(tokens / sec, 2),
            "t/s",
            round(ttf, 2),
            "ms",
            round(max(r["dup12"] for r in g), 3),
            "dup",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("output")
    p.add_argument("suite")
    p.add_argument("modes")
    p.add_argument("--cap", type=int)
    a = p.parse_args()
    assert re.fullmatch(r"[a-zA-Z0-9_-]+", a.name) and re.fullmatch(
        r"[a-zA-Z0-9_-]+", a.output
    )
    run(read_config(a.name), a.output, a.suite, a.modes, a.cap)
