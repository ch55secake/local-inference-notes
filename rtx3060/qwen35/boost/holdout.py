"""A second, separate set of everyday messages for final confirmation."""

import json
import re
import sys
from pathlib import Path

from prefill import measure

CASES = [
    (
        "Write a very short text to my sister saying that I've picked up the keys "
        "and can drop them at her house after six. No introduction."
    ),
    (
        "My neighbour offered me some spare tomatoes. Write a friendly reply "
        "accepting them and offering some basil in return. Just the reply."
    ),
    (
        "Write a two-sentence chat message to the team that the printer is fixed "
        "and they may need to resend any jobs from this morning."
    ),
    (
        "My friend has a driving test later today. Send them a quick encouraging "
        "message. Keep it relaxed. Give me only the text."
    ),
    (
        "Write a professional email to our printer asking for an updated quote for "
        "250 double-sided colour flyers on recycled paper, delivered by 8 May. "
        "Sign it Jo. At most 90 words."
    ),
    (
        "Draft an email to Priya with a brief recap of our design review. We're "
        "keeping the old logo, increasing the heading size, and meeting on "
        "Tuesday to look at a new proof. Be friendly and specific."
    ),
    (
        "Write a brief email to the running club saying Sunday's run will start "
        "at the library at 9 am. Explain that parking at the usual spot is closed "
        "and ask runners to share lifts where possible."
    ),
    (
        "Write a warm email thanking the local bookshop for hosting our discussion "
        "and asking if they would be open to a second event in June. Keep it under "
        "100 words. Sign it Kay."
    ),
    (
        "I always lose track of which leftovers are in the freezer. Suggest a "
        "simple low-tech system I can keep up for months. Be practical."
    ),
    (
        "I have a free Saturday, a stack of old magazines, string and scissors. "
        "What could I make? Pick two options and briefly describe how."
    ),
    (
        "Write about 120 words for our apartment newsletter on having an herb swap. "
        "Include an invitation for people who don't have plants yet."
    ),
    (
        "Write the first 150 words of a funny story about a retired bus driver "
        "who finds an unexpected passenger on his garden bench."
    ),
]


def run(tag):
    if not re.fullmatch("[a-z0-9]+", tag):
        raise ValueError("Invalid label")
    cfg = json.loads(Path(tag + ".local").read_text())
    with open(tag + ".holdout", "x") as out:
        for i, prompt in enumerate(CASES):
            turns = [{"role": "user", "content": prompt}]
            data = measure(cfg, f"new-{i + 1}", turns, 970 + i, 1536, 1)
            print(json.dumps(data), file=out, flush=True)
            print(i + 1, data["generated"], round(data["decode_tps"], 1), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
