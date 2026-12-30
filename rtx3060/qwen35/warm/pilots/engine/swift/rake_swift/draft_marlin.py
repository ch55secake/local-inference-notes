"""Pack a read-only copy of selected output rows for vLLM 0.36.0 Marlin."""


def build(weight, rows, bits):
    import torch
    from torch.nn import functional as F
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        apply_gptq_marlin_linear,
        marlin_permute_scales,
    )
    from vllm.scalar_type import scalar_types

    if (
        not weight.is_cuda
        or weight.dtype not in (torch.float16, torch.bfloat16)
        or tuple(weight.shape)
        not in (
            (248320, 4096),
            (4096, 8192),
            (248320, 2560),
            (2560, 5120),
            (rows, 2560),
            (rows, 4096),
        )
        or rows % 256
        or not 0 < rows <= weight.shape[0]
        or torch.is_grad_enabled()
    ):
        raise RuntimeError("Unexpected weight, shape or training mode.")
    kind = {4: scalar_types.uint4b8, 8: scalar_types.uint8b128}[bits]
    width = weight.size(1)
    size = 32
    bias = 1 << (bits - 1)
    device = weight.device
    per_int = 32 // bits
    shifts = torch.arange(0, 32, bits, device=device, dtype=torch.int32)
    packed = torch.empty(
        (width // 16, rows * 16 // per_int), device=device, dtype=torch.int32
    )
    scales = weight.new_empty((width // size, rows))
    empty = torch.empty(0, device=device, dtype=torch.int32)
    # Independent test vectors. Leave the engine's random state alone.
    gen = torch.Generator(device=device).manual_seed(9173)
    test = torch.randn((3, width), generator=gen, device=device, dtype=weight.dtype)
    reference = weight.new_empty((len(test), rows))

    def pack(start, end):
        count = end - start
        group = weight[start:end].reshape(-1, width // size, size).float()
        low, high = torch.aminmax(group, dim=-1, keepdim=True)
        scale = torch.maximum(-low / bias, high / (bias - 1)).clamp_min_(1e-6)
        scale = scale.to(weight.dtype)
        q = (group / scale).round_().clamp_(-bias, bias - 1).int()
        restored = (q.to(weight.dtype) * scale).reshape(count, width)
        reference[:, start:end] = F.linear(test, restored)
        gptq = (
            ((q.reshape(count, -1, per_int) + bias) << shifts)
            .sum(-1, dtype=torch.int32)
            .t()
            .contiguous()
        )
        packed[:, start * 16 // per_int : end * 16 // per_int] = ops.gptq_marlin_repack(
            gptq, width, count, bits
        )
        scales[:, start:end] = marlin_permute_scales(
            scale.squeeze(-1).t().contiguous(), width, count, size
        )

    # Restrict temporary storage. Each chunk is a whole number of Marlin tiles.
    for start in range(0, rows, 2048):
        pack(start, min(rows, start + 2048))

    def run(x):
        return apply_gptq_marlin_linear(
            input=x,
            weight=packed,
            weight_scale=scales,
            weight_zp=empty,
            workspace=None,
            wtype=kind,
            output_size_per_partition=rows,
            input_size_per_partition=width,
        )

    def relative(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()

    result = run(test)
    error = relative(result, reference)
    drift = relative(result, F.linear(test, weight[:rows]))
    if not (error < 0.02 and drift < (0.16 if bits == 4 else 0.03)):
        raise RuntimeError(f"Marlin validation failed {error=}, {drift=}")
    role = "fc" if width in (8192, 5120) else ("target" if rows == 248320 else "draft")
    print(
        f"Rake {role} Marlin W{bits} group {size} verified. "
        f"Relative errors to dequantized {error:.6f} and original {drift:.6f}.",
        flush=True,
    )
    return run


def experimental_head(target, draft, bits, tail):
    """Opt-in alternative target. This changes the main model's logits."""
    import torch

    language = (
        target.get_language_model() if hasattr(target, "get_language_model") else target
    )
    head = language.lm_head
    embedding = language.model.embed_tokens
    tied = head is embedding
    original = head.quant_method
    if (
        head is not draft.lm_head
        or tied != (head.weight.size(1) == 2560)
        or tied != (head.weight.data_ptr() == embedding.weight.data_ptr())
        or language.logits_processor.org_vocab_size != 248320
        or language.logits_processor.head_dtype not in (None, head.weight.dtype)
        or bits not in (4, 8, 16)
    ):
        raise RuntimeError("Unexpected vocabulary sharing for this checkpoint")
    with torch.no_grad():
        special = head.weight[tail:].clone()
        if bits == 16:
            if not tied:
                raise RuntimeError("Use the reference projection only with 4B")
            print("Rake original tied target projection enabled.", flush=True)
            return special
        packed_head = build(head.weight, 248320, bits)

        import os

        top = int(os.environ.get("P_PATCH", "0"))
        if top and (not tied or top not in (32, 64, 128, 256, 512)):
            raise RuntimeError("Tied 4B only")

        from . import head_audit

        audit = head_audit.start(head.weight, build) if top else None

        def score(x):
            if not top:
                return packed_head(x)
            if x.ndim != 2 or x.shape[0] > 128:
                return torch.nn.functional.linear(x, head.weight)
            logits = packed_head(x)
            choices = torch.topk(logits, top, dim=-1, sorted=False).indices
            w = head.weight.index_select(0, choices.reshape(-1)).reshape(
                x.shape[0], top, x.shape[-1]
            )
            exact = torch.bmm(w, x.unsqueeze(-1)).squeeze(-1)
            if audit is not None:
                checked = logits.scatter(1, choices, exact)
                audit(x, logits, checked)
                return checked
            logits.scatter_(1, choices, exact)
            return logits

        ids = torch.tensor(
            [1, 112, 385, 8733, 74748, 245095, 248044], device=special.device
        )
        ref = embedding(ids).clone()

        class LocalProjection:
            def embedding(self, layer, input_ids):
                if not tied:
                    raise RuntimeError("Unexpected call to an untied embedding")
                return original.embedding(layer, input_ids)

            def apply(self, layer, x, bias=None):
                if bias is not None:
                    raise RuntimeError("Unexpected bias in Qwen projection")
                return score(x)

        # The 4B model uses the same module for input and output. Its
        # original embedding lookup must keep the full source weights.
        head.quant_method = LocalProjection()
        if not tied:
            head.register_parameter("weight", None)
        torch.testing.assert_close(embedding(ids), ref, rtol=0, atol=0)
        probe = special[:2]
        actual = target.compute_logits(probe)
        torch.testing.assert_close(actual, score(probe), rtol=0.01, atol=0.01)
        if top:
            chosen = torch.topk(packed_head(probe), top, dim=-1, sorted=False).indices
            full = torch.nn.functional.linear(probe, head.weight)
            torch.testing.assert_close(
                actual.gather(1, chosen), full.gather(1, chosen), rtol=0.025, atol=0.008
            )
            print(f"Rake checked {top} full precision scores per row.", flush=True)
    print(f"Rake target W{bits} enabled. Main logits can change.", flush=True)
    return special
