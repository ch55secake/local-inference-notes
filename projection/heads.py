"""A within-engine comparison of the original and Sprint output layers.

Only one unfinished request is permitted. The tapped layer forwards embedding
lookups unchanged. Paired score probes happen after the timed requests.
"""

import json
from collections import Counter
from pathlib import Path

import engine as lab

GROUPS = ("writing", "checks", "new-code", "new-edits")
DRAFT = "english"
DELTA = 100003
SAMPLE = ("tied@4", "sprint@4", "tied@6", "sprint@6")
CODE = SAMPLE[:2]


def plan(deck):
    for group in GROUPS:
        arms = SAMPLE if group in ("writing", "checks") else CODE
        for entry, order, rep in lab.plan(deck, [group], arms, 2):
            seed = (
                entry["seed"] + rep * DELTA if entry["temperature"] else entry["seed"]
            )
            yield dict(entry, seed=seed), order, rep


def probes(deck):
    for item in deck:
        yield dict(item, cap=min(item["cap"], 64))


class Route:
    def __init__(self, layer):
        self.layer = layer
        self.sprint = layer.quant_method
        self.original = self.sprint.original_projection
        self.scorer = None
        self.calls = Counter()
        self.probing = False
        self.rows = []

    def embedding(self, layer, input_ids):
        if layer is not self.layer:
            raise RuntimeError("Unexpected embedding")
        return self.original.embedding(layer, input_ids)

    def apply(self, layer, x, bias=None):
        if layer is not self.layer or self.scorer is None or bias is not None:
            raise RuntimeError("Unexpected call to the output projection")
        if x.ndim != 2 or not 0 < x.shape[0] <= 128 or x.shape[1] != 2560:
            raise RuntimeError("Unexpected number of sampled rows")
        self.calls[int(x.shape[0])] += 1
        scores = self.scorer.apply(layer, x)
        if self.probing:
            import torch

            if self.scorer is not self.original:
                raise RuntimeError("Probe requires original generation")
            fast = self.sprint.apply(layer, x)
            a = scores.float()
            b = fast.float()
            tv = ((a / 0.7).softmax(-1) - (b / 0.7).softmax(-1)).abs().sum(-1) * 0.5
            self.rows.append(torch.stack((a.argmax(-1), b.argmax(-1), tv), dim=-1))
        return scores

    def measure(self, model, bank, number, item, arm, probing=False):
        head, width = lab.unpack(arm, 4)
        if (
            arm not in SAMPLE
            or self.layer.quant_method is not self
            or self.scorer is not None
            or model.has_unfinished_requests()
            or (probing and arm != "tied@4")
        ):
            raise ValueError("Switch the projection only on an idle model")
        self.calls.clear()
        self.rows.clear()
        self.probing = probing
        self.scorer = self.original if head == "tied" else self.sprint
        try:
            r = lab.measure(model, bank, number, item, DRAFT, width)
            if not self.calls or model.has_unfinished_requests():
                raise RuntimeError("Missing target projection or unfinished request")
            r.update(head=head, projection_calls=dict(self.calls))
            if probing:
                r["scores"] = [
                    [[int(a), int(b), round(tv, 9)] for a, b, tv in tensor.tolist()]
                    for tensor in self.rows
                ]
            return r
        finally:
            self.probing = False
            self.scorer = None
            self.rows.clear()


def attach(model, bank):
    runner = model.model_executor.driver_worker.worker.model_runner
    target = runner.model
    lang = (
        target.get_language_model() if hasattr(target, "get_language_model") else target
    )
    layer = lang.lm_head
    if (
        layer is not lang.model.embed_tokens
        or type(layer.quant_method).__name__ != "LocalProjection"
        or layer.weight.data_ptr() != bank.weight.data_ptr()
        or layer.weight.element_size() != 2
        or tuple(layer.weight.shape) != (248320, 2560)
        or not layer.weight.is_cuda
        or not runner.rejection_sampler.use_block_verification
        or runner.rejection_sampler.fly_window_size
        or set(bank.options) != {DRAFT}
        or model.has_unfinished_requests()
    ):
        raise RuntimeError("Unexpected target, drafter or verifier")
    route = Route(layer)
    layer.quant_method = route
    return route


def save(f, row):
    print(json.dumps(row, separators=(",", ":")), file=f, flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    deck = json.loads(Path("prompts.json").read_text())
    assert len(deck) == 90
    jobs = list(plan(deck))
    assert len(jobs) == 180 and sum(len(order) for _, order, _ in jobs) == 576
    print("Comparing two target projections with one MTP drafter", flush=True)
    initial = lab.CLOCK()
    model, bank = lab.start([6, 4])
    route = attach(model, bank)
    ready = lab.CLOCK()
    print("Engine ready", ready - initial, lab.footprint(), flush=True)
    number = 0
    with Path("prime.jsonl").open("x") as fp:
        for group in ("new-code", "checks"):
            primer = next(r for r in deck if r["group"] == group)
            for arm in SAMPLE:
                item = dict(primer, case="prime-" + group, cap=48)
                row = route.measure(model, bank, number, item, arm)
                print(
                    "Prime",
                    arm,
                    row["projection_calls"],
                    len(row["chunks"]),
                    flush=True,
                )
                save(fp, row)
                number += 1
    meta = {
        "engine_s": round(ready - initial, 3),
        "prime_s": round(lab.CLOCK() - ready, 3),
        "groups": GROUPS,
        "serial": True,
        "repeats": 2,
        "verifier": "block",
        "drafter": DRAFT,
        "widths": [6, 4],
        "code": CODE,
        "sampled": SAMPLE,
        "draft_scale": 0.8,
        "shape": list(route.layer.weight.shape),
        "dtype": str(route.layer.weight.dtype),
        "original": type(route.original).__name__,
        "sprint": type(route.sprint).__name__,
        "footprint_after_prime": lab.footprint(),
    }
    Path("experiment.json").write_text(json.dumps(meta, indent=2) + "\n")
    with Path("result.jsonl").open("x") as fp:
        for item, order, rep in jobs:
            temp, mem = lab.idle_cooling()
            durations = []
            for ordinal, arm in enumerate(order):
                row = route.measure(model, bank, number, item, arm)
                row.update(rep=rep, ordinal=ordinal, block_temp=temp, block_mem=mem)
                save(fp, row)
                durations.append(f"{arm} {row['generated']}t {row['e2e_ms']:.0f}ms")
                number += 1
            print("Pair", number, item["case"], ", ".join(durations), flush=True)
    print("Timed requests complete", number, lab.footprint(), flush=True)
    with Path("scores.jsonl").open("x") as fp:
        for item in probes(deck):
            lab.idle_cooling()
            row = route.measure(model, bank, number, item, "tied@4", probing=True)
            save(fp, row)
            number += 1
    print("Finished", number, "requests including probes", lab.footprint(), flush=True)


if __name__ == "__main__":
    main()
