"""CPU reference for copying from visible input or already accepted output."""

from collections import defaultdict

WINDOW = 12
MODES = ("native", "prompt", "weighted", "follow")


class Copier:
    def __init__(self, source):
        self.source = tuple(source)
        self.history = list(source)
        self.index = defaultdict(list)
        for i, tok in enumerate(source):
            self.index[tok].append(i)
        self.offset = 0

    def append(self, tokens):
        for t in tokens:
            self.index[t].append(len(self.history))
            self.history.append(t)

    def longest(self, prompt_only=False, maximum=5):
        # The rightmost previous occurrence of the longest matching suffix.
        # An overlapping match may end one token before the current prefix ends.
        h = self.history
        end = len(self.source) if prompt_only else len(h)
        win, position = 0, 0
        for i in reversed(self.index[h[-1]]):
            if i + 1 >= end:
                continue
            n = 1
            while n < maximum and i >= n and h[i - n] == h[-1 - n]:
                n += 1
            if n > win:
                win, position = n, i + 1
                if n == maximum:
                    break
        return h, position, end

    def align(self, follow):
        # Each matching suffix token casts a vote for a continuation index.
        # The recent three get extra weight. Follow breaks ties by displacement
        # from the previous alignment, then by rightmost position.
        src = self.source
        written = len(self.history) - len(src)
        points = defaultdict(int)
        for distance in range(1, min(written, WINDOW) + 1):
            token = self.history[-distance]
            for i in self.index[token]:
                candidate = i + distance
                if candidate >= len(src):
                    break
                points[candidate] += 2 + 4 * (distance <= 3) + 2 * (distance == 1)
        if not follow:
            choice = max(points, key=lambda p: (points[p], p), default=0)
        elif points:
            guess = written + self.offset
            choice = max(points, key=lambda p: (points[p], -abs(p - guess), p))
            self.offset = choice - written
        else:
            choice = 0
        return src, choice, len(src)

    def propose(self, k, mode):
        if k < 1 or len(self.history) <= len(self.source):
            raise ValueError("Append at least one generated token before proposing")
        if mode in ("native", "prompt"):
            src, pos, end = self.longest(mode == "prompt")
        elif mode in ("weighted", "follow"):
            src, pos, end = self.align(mode == "follow")
        else:
            raise ValueError(mode)
        prefix = list(src[pos : min(end, pos + k)]) if pos else []
        return prefix + [self.history[-1]] * (k - len(prefix))


def simulate(prompt, output, k, mode):
    """Condition on a fixed answer. No future tokens enter the proposer."""
    if not prompt or not output:
        raise ValueError("Need nonempty input and output")
    model = Copier(prompt)
    model.append(output[:1])
    endpoints = [1]
    while (start := endpoints[-1]) < len(output):
        draft = model.propose(k, mode)
        stop = start
        for candidate in draft:
            if stop >= len(output) or candidate != output[stop]:
                break
            stop += 1
        stop = min(len(output), stop + 1)
        model.append(output[start:stop])
        endpoints.append(stop)
    return endpoints
