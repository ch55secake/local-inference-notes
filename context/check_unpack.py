"""GPU-only comparison with a direct gather, FP32 product and BF16 rounding."""

import json

import torch
from unpack import PAGE, expand


def main():
    torch.manual_seed(930673)
    device = "cuda"
    for layout in ("NHD", "HND"):
        backing = torch.randint(
            -127, 128, (8, PAGE, 4, 520), dtype=torch.int8, device=device
        )
        block = backing[1:7]
        if layout == "HND":
            block = block.transpose(1, 2).contiguous().transpose(1, 2)
        for half in (0, 1):
            vals = block[..., half * 260 : (half + 1) * 260]
            scale = vals[..., 256:].view(torch.float32).squeeze(-1)
            scale.copy_(torch.rand_like(scale))
            table = torch.tensor([[4, 2, 1, 3, 5, 0]], dtype=torch.int32, device=device)
            gathered = (
                (vals[..., :256].float() * scale[..., None])
                .bfloat16()
                .index_select(0, table[0])
            )
            for size in (
                1,
                15,
                16,
                17,
                PAGE - 1,
                PAGE,
                PAGE + 1,
                PAGE * 5 + 217,
                PAGE * 6,
            ):
                dst = torch.full_like(
                    gathered,
                    -1000,
                    dtype=torch.bfloat16,
                    memory_format=torch.contiguous_format,
                )
                length = torch.tensor([size], device=device, dtype=torch.int32)
                expand(vals, scale, table, length, PAGE * 6, dst)
                exact = torch.equal(
                    dst.flatten(0, 1)[:size], gathered.flatten(0, 1)[:size]
                )
                clean = torch.all(dst.flatten(0, 1)[size:] == -1000).item()
                if not (exact and clean):
                    raise ValueError((layout, half, size, exact, clean))
                print(
                    json.dumps(
                        {
                            "layout": layout,
                            "half": half,
                            "slots": size,
                            "exact": exact,
                            "tail": clean,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
