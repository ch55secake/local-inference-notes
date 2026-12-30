"""Optional separate model variant. Compress the target output projection only.

This changes the verifier and is deliberately excluded from comparisons
that require an unchanged verifier. Never overwrite the staged source.
"""

import argparse
import json
import shutil
from copy import deepcopy
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from pack_draft import quantize

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("variant", choices=["q4h8", "q4h4"])
args = parser.parse_args()
bits = int(args.variant[-1])
group = 128 if bits == 8 else 32
root = Path(__file__).resolve().parent / "models"
src = root / "q4"
dest = root / args.variant
assert not dest.exists() and shutil.disk_usage(root).free > 12 * 2**30
cfg = json.loads((src / "config.json").read_text())
assert cfg["model_type"] == "qwen3" and not cfg["tie_word_embeddings"]
spec = cfg["quantization_config"]
assert spec["ignore"] == ["lm_head"]
spec["ignore"] = []
targets = spec["config_groups"]
scheme = deepcopy(targets["group_0"])
scheme.update(targets=["lm_head"])
scheme["weights"].update(num_bits=bits, group_size=group, actorder=None)
spec.pop("version", None)
spec["config_groups"] = {"output_head": scheme, **targets}
torch.set_num_threads(1)
tensors = load_file(str(src / "model.safetensors"), device="cpu")
w = tensors.pop("lm_head.weight")
assert list(w.shape) == [151936, 2560] and w.dtype == torch.bfloat16
packed, scales, relerr = quantize(w, bits, group)
assert relerr < (0.015 if bits == 8 else 0.15)
print("lm_head.weight", list(w.shape), f"rel_RMSE={relerr:.5f}", flush=True)
tensors["lm_head.weight_packed"] = packed
tensors["lm_head.weight_scale"] = scales
tensors["lm_head.weight_shape"] = torch.tensor(w.shape, dtype=torch.int64)
dest.mkdir(mode=0o700)
for basename in [
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
    "tokenizer_config.json",
]:
    shutil.copyfile(src / basename, dest / basename)
out = dest / "model.safetensors"
save_file(tensors, str(out), metadata={"format": "pt"})
(dest / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
print(args.variant, out.stat().st_size, "bytes", flush=True)
