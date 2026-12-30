"""Compare both GPU draft kernels with a CPU reference, using synthetic rows."""

import random

import torch

from rake_align import _rank, _read

rng = random.Random(321)
window = 12


def reference(src, answer, active, allow_gaps, k):
    last = answer[-1] if answer else src[-1]
    best = (0, 0)
    for p in range(1, len(src)) if active else ():
        points = 0
        shifted = {d: -100 for d in [-2, -1, 1, 2]} if allow_gaps else {}
        for i, a in enumerate(reversed(answer[-window:]), 1):
            weight = 2 + 4 * (i <= 3) + 2 * (i == 1)
            for d, prior in shifted.items():
                enter = points - 3 - d * d if points > 0 else -100
                at = p - i + d
                shifted[d] = max(prior, enter) + (
                    weight if 0 <= at < p and src[at] == a else 0
                )
            if i <= p and src[p - i] == a:
                points += weight
        best = max(best, (max([points, *shifted.values()]), p))
    copy = src[best[1] : best[1] + k] if best[0] else []
    return copy + [last] * (k - len(copy))


def verify(k):
    n = 4
    width = 256
    stride = 4096
    blocks = stride // width
    count = 0
    for trial in range(12):
        prompts = []
        answers = []
        order = list(range(n))
        rng.shuffle(order)
        active = [int((trial + b) % 6 != 0) for b in range(n)]
        for i in range(n):
            length = [1, 2, 15, 254, 256, 257, 409, 1111, 4032][(trial + i) % 9]
            src = [rng.randint(0, 17) for _ in range(length)]
            at = rng.randrange(length)
            reply = src[max(at - window, 0) : at + 1]
            if trial % 4 == 0:
                reply[-1] = 70
            if trial % 4 == 1:
                reply.insert(-2, 71)
            if trial % 4 == 2 and len(reply) > 5:
                del reply[-4:-2]
            if trial % 5 == 3:
                reply = []
            prompts.append(src)
            answers.append(reply)

        def gpu(x, dtype=torch.int32):
            return torch.tensor(x, dtype=dtype, device="cuda")

        history = gpu(
            [
                s + a + [82] * (stride - len(s) - len(a))
                for s, a in zip(prompts, answers)
            ]
        )
        prev = gpu([(s + a)[-1] for s, a in zip(prompts, answers)], torch.int64)
        slots = gpu(order)
        lens = gpu([len(s) + len(a) for s, a in zip(prompts, answers)])
        pl = gpu(list(map(len, prompts)))
        enabled = gpu(active)
        scores = torch.empty(n, blocks, device="cuda", dtype=torch.int64)
        result = torch.empty(n, k, device="cuda", dtype=torch.int64)
        for gaps in (False, True):
            _rank[(n, blocks)](
                history,
                stride,
                slots,
                lens,
                pl,
                enabled,
                scores,
                blocks,
                width,
                window,
                gaps,
                num_warps=4,
            )
            _read[(n,)](
                history,
                stride,
                slots,
                pl,
                prev,
                scores,
                result,
                blocks,
                blocks,
                k,
                1 << (k - 1).bit_length(),
                num_warps=1,
            )
            expected = [
                reference(prompts[r], answers[r], active[b], gaps, k)
                for b, r in enumerate(order)
            ]
            got = result.tolist()
            for b, (a, y) in enumerate(zip(expected, got)):
                assert a == y, (k, trial, gaps, b, order, a, y)
                count += 1
    return count


if __name__ == "__main__":
    rows = sum(verify(k) for k in (31, 47))
    print(
        f"GPU and CPU agreed on all {rows} synthetic draft rows at K=31 and K=47, including reordered and inactive slots."
    )
