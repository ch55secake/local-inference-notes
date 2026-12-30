"""Record only probability mass overlap for an offline temperature diagnostic."""

import json
from pathlib import Path

SCALES = [0.60, 0.75, 0.85, 0.925, 1.0, 1.075, 1.15, 1.25, 1.4, 1.6]


def enable(name):
    import torch
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs

    original = rs.rejection_sample
    if getattr(original, "_examined", False):
        return
    path = Path(name + ".overlap")

    def record(*args, **kwargs):
        target, cache, proposals, _, _, req, _, _, temperatures, _, n, _ = args[:12]
        result = original(*args, **kwargs)
        if (
            len(req) != 1
            or cache is None
            or cache.row_mapping is not None
            or len(target) != n + 1
            or torch.cuda.is_current_stream_capturing()
            or not Path(name + ".watch").exists()
        ):
            return result
        slot = req.item()
        temp = float(temperatures[slot])
        if temp <= 0 or proposals[1].item() < 0:
            return result
        p = torch.softmax(target[:-1].float(), 1)
        qlogits = cache.values[slot].float() / temp
        stats = []
        for scale in SCALES:
            q = torch.softmax(qlogits / scale, 1)
            stats.append(torch.minimum(p, q).sum(1))
        data = {
            "n": n,
            "temperature": temp,
            "length": int(result[1].item()),
            "scales": SCALES,
            "overlaps": torch.stack(stats, dim=1).tolist(),
        }
        with path.open("a") as f:
            print(json.dumps(data), file=f)
        return result

    record._examined = True
    rs.rejection_sample = record


def review(files):
    import sys
    from statistics import mean

    for file in files:
        rows = [json.loads(x) for x in Path(file).read_text().splitlines()]
        print(file, len(rows), "snapshots, scales", SCALES)
        n = rows[0]["n"]
        for pos in range(n):
            relevant = [r["overlaps"][pos] for r in rows if r["length"] >= pos + 1]
            values = [mean(col) for col in zip(*relevant, strict=True)]
            print(
                pos,
                len(relevant),
                [round(x, 4) for x in values],
                "best",
                SCALES[values.index(max(values))],
                file=sys.stdout,
            )


if __name__ == "__main__":
    import sys

    review(sys.argv[1:])
