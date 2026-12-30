"""Pilot only. Compare alternative target projections on identical 4B rows."""

import json
import os
import re
from pathlib import Path


def start(weight, build):
    tag = os.environ.get("P_AUDIT", "")
    if not tag:
        return None
    import torch
    from torch.nn import functional as F

    assert re.fullmatch("[a-z][a-z0-9]{1,8}", tag)
    path = Path.cwd() / (tag + ".trace")
    toggle = Path.cwd() / (tag + ".audit")
    assert not path.exists()
    eight = build(weight, 248320, 8)
    recorded = 0

    def audit(x, raw, corrected):
        nonlocal recorded
        if (
            recorded >= 4000
            or torch.cuda.is_current_stream_capturing()
            or not toggle.is_file()
        ):
            return
        teacher = F.linear(x, weight)
        gold = torch.topk(teacher, 20, dim=-1).indices
        probs = torch.softmax(teacher.float() / 0.7, -1)

        def measure(values):
            chosen = torch.topk(values, 20, dim=-1).indices
            match = gold[:, 0] == chosen[:, 0]
            hit = (chosen.unsqueeze(1) == gold.unsqueeze(2)).any(-1).sum(-1)
            tv = (torch.softmax(values.float() / 0.7, -1) - probs).abs().sum(-1) * 0.5
            return torch.stack((match.float(), hit.float(), tv), -1)

        results = {
            k: measure(t)
            for k, t in (("eight", eight(x)), ("four", raw), ("corrected", corrected))
        }
        indices = torch.topk(raw, 512, dim=-1).indices
        full = teacher.gather(1, indices)
        for n in [32, 64, 128, 256, 512]:
            alt = raw.scatter(1, indices[:, :n], full[:, :n])
            results[f"ref{n}"] = measure(alt)
        cpu = torch.stack(list(results.values())).cpu().tolist()
        with path.open("a") as fp:
            print(json.dumps(dict(zip(results, cpu)), separators=(",", ":")), file=fp)
        recorded += x.shape[0]

    return audit
