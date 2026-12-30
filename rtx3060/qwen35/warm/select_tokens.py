"""Build an English draft index from wordfreq. Never restrict the main model."""

import argparse
import json
from collections import Counter
from pathlib import Path


def lexicon(tokenizer):
    from wordfreq import top_n_list

    words = top_n_list("en", 110000)
    scores = Counter()
    for group in range(0, len(words), 2500):
        chosen = words[group : group + 2500]
        forms = [
            (lambda x: " " + x, 1.0),
            (lambda x: x, 0.125),
            (lambda x: " " + x.capitalize(), 0.090),
            (lambda x: x.capitalize(), 0.0625),
        ]
        for transform, weight in forms:
            ids = tokenizer.encode_batch(
                [transform(w) for w in chosen], add_special_tokens=False
            )
            for rank, encoded in enumerate(ids, group + 1):
                # Weight later word pieces as well as whole words.
                value = weight / (50 + rank)
                for piece in encoded.ids:
                    scores[piece] += value
    return scores


def rank_ids(tok):
    score = lexicon(tok)
    order = sorted(
        range(4096, 248032), key=lambda x: (-(score[x] + 0.040 / (x + 1000)), x)
    )
    return list(range(4096)) + order


def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=49152)
    opt = p.parse_args()
    t = Tokenizer.from_file(str(opt.tokenizer))
    if hasattr(t, "compile"):
        t = t.compile()
    assert t.id_to_token(248044) == "<|endoftext|>"
    ids = rank_ids(t)
    result = {
        "source": "English word frequency estimates from wordfreq 3.1.1, Robyn Speer, https://github.com/rspeer/wordfreq. Converted to Qwen token IDs and reordered with a low-ID prior. This derived index is CC BY-SA 4.0. See https://creativecommons.org/licenses/by-sa/4.0/ and the attribution in SOURCES.md.",
        "ids": ids[: opt.count],
    }
    opt.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
