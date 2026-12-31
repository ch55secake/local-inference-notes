"""Test using the already computed first MTP token on weak source matches."""

from longer import change

# Two consecutive recent matches score 8 + 6. All scores are even, so adding
# one to a weak match can never lift it above a strong match.
THRESHOLD = 14


def rank_score(points, token, guess, vocab):
    """Scalar reference for the conditional score in the private scan."""
    if points >= THRESHOLD or guess < 0 or guess >= vocab:
        return points
    return 1 + points if token == guess else 0


def configure(root):
    """Keep the same greedy verifier, proposal width and backoff rule."""
    plugin = root / "swift/rake_swift"
    router = plugin / "source_proposals.py"
    lookup = plugin / "rake_align.py"
    change(
        router,
        "    lookup.max_n = 12",
        """    lookup.max_n = 12
    lookup.hint_vocab = cfg.model_config.get_vocab_size()""",
    )
    change(
        router,
        '        propose(self, input_batch, *args, **{**kw, "num_speculative_tokens": 1})\n'
        "        ids = self._rake_lookup.propose(input_batch, *args, **kw)",
        '        guess = propose(self, input_batch, *args, **{**kw, "num_speculative_tokens": 1})\n'
        "        ids = self._rake_lookup.propose(input_batch, *args, rake_hint=guess, **kw)",
    )
    change(
        lookup,
        "Only the current request's prompt supplies draft tokens.",
        "Weak source matches can use the first token proposed by MTP.",
    )
    change(
        lookup,
        "    ranks,\n",
        "    hint,\n    hint_stride,\n    vocab: tl.constexpr,\n    ranks,\n",
        2,
    )
    change(
        lookup,
        "    # On ties, favor the later passage. Use 64 bits for the packed score.",
        f"""    # Keep any match with at least {THRESHOLD} points. For weaker matches,
    # seek a continuation that starts with the one MTP token already paid for.
    guess = tl.load(hint + b * hint_stride).to(tl.int32)
    usable = (guess >= 0) & (guess < vocab)
    ahead = tl.load(start + pos, mask=pos < source, other=-1)
    weak = tl.where((pos < source) & (ahead == guess), 1 + points, 0)
    points = tl.where(usable & (points < {THRESHOLD}), weak, points)
    # On ties, favor the later passage. Use 64 bits for the packed score.""",
    )
    change(
        lookup,
        "    pad = tl.load(previous + r)",
        """    pad = tl.load(previous + r)
    guess = tl.load(hint + b * hint_stride).to(tl.int32)
    pad = tl.where((rank == 0) & (j == 0) & (guess >= 0) & (guess < vocab),
                   guess, pad)""",
    )
    change(
        lookup,
        "        state = self.req_states",
        """        hint = kwargs["rake_hint"]
        if hint.ndim != 2 or hint.shape[0] != n or hint.shape[1] < 1:
            raise RuntimeError("Expected a batch of first MTP tokens")
        state = self.req_states""",
    )
    change(
        lookup,
        "            self.scratch,\n",
        "            hint,\n            hint.stride(0),\n            self.hint_vocab,\n            self.scratch,\n",
        2,
    )
