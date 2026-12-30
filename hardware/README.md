# Does Qwen4 fit in 12 GiB?

**None of the three W4A16 releases checked here fits as a GPU-resident text model on the RTX 3060.** A larger host memory kit would help with build traffic and cold starts. It would leave the card's 12 GiB unchanged.

Qwen4-35B-A3B activates about 3.8B parameters per token. Different tokens route to different experts. The [architecture overview](https://huggingface.co/blog/qwen4) describes 35B main parameters plus 20.5B per-layer n-gram embedding (PLE) parameters. Storing just the main 35 billion values at exactly four bits each takes about 16.3 GiB. That estimate omits quantization metadata, attention state and runtime memory.

## Metadata check

On 30 December 2026 we read the checkpoint indexes and file sizes at [seven fixed revisions](revisions.json). No model tensor or model code was requested. These are sizes of files on the Hub. The right column adds only shards whose **every** tensor is part of the language model or its output layer. It drops every file touching a vision, PLE, MTP or unknown component, even if most of the file holds ordinary text weights. This deliberately undercounts the text weights and includes small safetensors headers. A checkpoint with one mixed shard scores zero in this column.

| Release | All shards, GiB | Wholly text shards, GiB |
|---|---:|---:|
| [Qwen4 35B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 105.84 | 57.59 |
| [Qwen4 FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 56.03 | 28.86 |
| [Brian6145 AWQ](https://huggingface.co/Brian6145/Qwen4-35B-A3B-AWQ-INT4) | 42.60 | 15.01 |
| [ldd19 AWQ](https://huggingface.co/ldd19/Qwen4-35B-A3B-AWQ-W4A16-FP8PLE) | 42.25 | 14.80 |
| [Avesed INT4](https://huggingface.co/Avesed/Qwen4-35B-A3B-INT4-W4A16) | 43.66 | 15.01 |
| [Qwen3.5 4B AWQ](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit) | 3.76 | 0.00 |
| [Qwen3.5 9B AWQ](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit) | 8.45 | 3.22 |

The 4B and 9B rows give scale for the two tested models on the same card. Both models have run there. The Qwen4 rows describe feasibility only. Shard totals use the Hub's individual file lengths because the declared total in one INT4 index differs by about 20 GB. File sizes alone cannot predict peak runtime memory.

## What extra RAM could change

[vLLM 0.36.0](https://docs.vllm.ai/en/v0.36.0/features/engram/) supports hosting conditional lookup tables in CPU memory on supported platforms. The [Brian6145 checkpoint](https://huggingface.co/Brian6145/Qwen4-35B-A3B-AWQ-INT4) describes roughly 19 GiB of pinned host memory for its FP8 tables. The remaining weights still exceed the card on this machine. Moving frequently accessed experts to system memory or disk, pruning experts or using a different low-bit runtime would change the experiment. No such offload was tested. A release advertising 12 GB compatibility needs a separate check of its runtime and residency requirements.

## Reproduce

```sh
python3 -SB hardware/catalogue.py
# Optional network check using only JSON metadata
python3 -SB hardware/catalogue.py --refresh
```

[The catalogue](catalogue.json) includes the byte count and tensor categories for each shard. The script checks that the index and the Hub list exactly the same files.
