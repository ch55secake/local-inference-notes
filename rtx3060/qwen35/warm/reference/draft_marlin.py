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
        or weight.shape != (248320, 4096)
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
    role = "target" if rows == weight.shape[0] else "draft"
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
    if (
        head is not draft.lm_head
        or head.weight.data_ptr() == language.model.embed_tokens.weight.data_ptr()
        or language.logits_processor.org_vocab_size != 248320
        or language.logits_processor.head_dtype not in (None, head.weight.dtype)
        or bits not in (4, 8)
    ):
        raise RuntimeError("The experimental output layer requires untied weights")
    with torch.no_grad():
        special = head.weight[tail:].clone()
        packed_head = build(head.weight, 248320, bits)

        class LocalProjection:
            def apply(self, layer, x, bias=None):
                if bias is not None:
                    raise RuntimeError("Unexpected bias in Qwen projection")
                return packed_head(x)

        # This separate experiment changes just this instance's untied
        # output projection. Discard the full allocation after packing.
        head.quant_method = LocalProjection()
        head.register_parameter("weight", None)
        probe = special[:2]
        actual = target.compute_logits(probe)
        torch.testing.assert_close(actual, packed_head(probe), rtol=0.01, atol=0.01)
    print(f"Rake target W{bits} enabled. Main logits can change.", flush=True)
    return special
