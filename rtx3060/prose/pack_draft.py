"""Weight-only INT compression of the small EAGLE-3 draft. The 4B verifier is read-only."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def quantize(w, bits, group):
    limit = 2 ** (bits - 1)
    lanes = 32 // bits
    shifts = torch.arange(lanes, dtype=torch.int32) * bits
    packs = []
    scales = []
    distortion = 0.0
    power = 0.0
    for rows in w.split(256):
        x = rows.float().reshape(-1, group)
        scale = torch.maximum(
            x.amax(1, keepdim=True) / (limit - 1), -x.amin(1, keepdim=True) / limit
        ).clamp(min=1e-10)
        # Find a clipping factor separately for every group by reconstruction error.
        best_error = torch.full_like(scale, float("inf"))
        best_scale = scale
        for f in (
            (1.0, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82)
            if bits == 4
            else (1.0, 0.997)
        ):
            trial = (scale * f).bfloat16().float()
            q = (x / trial).round().clamp(-limit, limit - 1)
            err = (q * trial - x).square().sum(1, keepdim=True)
            best_scale = torch.where(err < best_error, trial, best_scale)
            best_error = torch.minimum(err, best_error)
        codes = (x / best_scale).round().clamp(-limit, limit - 1).to(
            torch.int32
        ) + limit
        # Compressed-tensors stores unsigned little-endian lanes offset by 2^(bits-1).
        packed = (codes.reshape(-1, lanes) << shifts).sum(1, dtype=torch.int32)
        recovered = (packed[:, None] >> shifts) & (2 * limit - 1)
        assert torch.equal(recovered, codes.reshape(-1, lanes))
        distortion += best_error.sum().item()
        power += x.square().sum().item()
        packs.append(packed.reshape(len(rows), -1))
        scales.append(best_scale.bfloat16().reshape(len(rows), -1))
    return torch.cat(packs), torch.cat(scales), (distortion / power) ** 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "variant",
        choices=["e4", "e8", "e4body", "e8body", "e4head", "e8head", "e4g32", "e4g64"],
    )
    args = parser.parse_args()
    variant = args.variant
    bits = int(variant[1])
    group = 32 if variant.endswith("g32") else 64 if variant.endswith("g64") else 128
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent / "models"
    source = root / "eagle"
    dest = root / variant
    dest.mkdir(mode=0o700, exist_ok=False)
    cfg = json.loads((source / "config.json").read_text())
    assert (
        cfg["architectures"] == ["LlamaForCausalLMEagle3"]
        and cfg["draft_vocab_size"] == 32000
    )
    spec = json.loads((root / "q4/config.json").read_text())["quantization_config"]
    spec.pop("version", None)
    spec["ignore"] = ["lm_head"] if variant.endswith("body") else []
    scheme = spec["config_groups"]["group_0"]
    scheme["weights"].update(group_size=group, num_bits=bits, actorder=None)
    scheme["targets"] = (
        ["lm_head"]
        if variant.endswith("head")
        else ["Linear", "lm_head"]
        if not variant.endswith("body")
        else ["Linear"]
    )
    cfg["quantization_config"] = spec
    state = load_file(str(source / "model.safetensors"), device="cpu")
    out = {}
    for name, t in state.items():
        head = name == "lm_head.weight"
        if (
            t.ndim != 2
            or not name.endswith(".weight")
            or (variant.endswith("body") and head)
            or (variant.endswith("head") and not head)
        ):
            out[name] = t
            continue
        assert t.shape[1] % group == 0
        packed, scales, relerr = quantize(t, bits, group)
        assert torch.isfinite(scales).all() and relerr < 0.18
        print(name, list(t.shape), f"rel_RMSE={relerr:.4f}", flush=True)
        key = name.removesuffix("weight")
        out[key + "weight_packed"] = packed
        out[key + "weight_scale"] = scales
        out[key + "weight_shape"] = torch.tensor(t.shape, dtype=torch.int64)
    save_file(out, str(dest / "model.safetensors"), metadata={"format": "pt"})
    (dest / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(variant, (dest / "model.safetensors").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
