# Does Qwen4 fit in 12 GiB?

**The smallest of the seven Qwen4 releases tested has 14.60 GiB of language weights alone.** That already exceeds the 3060's 12 GiB. This figure excludes the n-gram tables, vision encoder, multi-token prediction (MTP) weights, headers, KV cache and runtime. It assumes the stored representation and all the ordinary language weights resident on one GPU.

[Byte counts](payload.csv) · [Per-shard results](payload.json) · [Pinned revisions](revisions.json) · [Range reader](payload.py)

## Why the active count is misleading

Qwen4-35B-A3B activates about 3.8B parameters per token. Different tokens route to different experts. The [architecture overview](https://huggingface.co/blog/qwen4) describes 35B main parameters plus 20.5B per-layer n-gram embedding (PLE) parameters. Storing just the main 35 billion values at exactly four bits each would take about 16.3 GiB. Real releases leave some layers at higher precision. For example, the [Humming two-bit configuration](https://huggingface.co/gc558/Qwen4-35B-A3B-G1-OPD-QAD-W2A16-Humming/blob/1f64008ae14173c9d52f6253fa2604191283c80c/config.json) excludes the input embeddings, output head, attention layers and shared experts from its two-bit scheme.

## Storage by component

Results in GiB, rounded to two decimals. The last two rows are controls. Both smaller models have run on this card. Each row points to a specific public revision.

| Release | All files¹ | Language weights | PLE |
|---|---:|---:|---:|
| [Qwen4 35B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) | 105.84 | 65.22 | 38.19 |
| [Qwen4 FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e) | 56.03 | 35.23 | 19.11 |
| [Brian6145 AWQ](https://huggingface.co/Brian6145/Qwen4-35B-A3B-AWQ-INT4/tree/0263a46e68b020fc4b6f2ebe6699a3ff3c9571e0) | 42.60 | 22.19 | 19.09 |
| [ldd19 AWQ](https://huggingface.co/ldd19/Qwen4-35B-A3B-AWQ-W4A16-FP8PLE/tree/4814c0c91835681d937dfdbd4f3097f1e4d0ca7f) | 42.25 | 20.69 | 19.11 |
| [Avesed INT4](https://huggingface.co/Avesed/Qwen4-35B-A3B-INT4-W4A16/tree/884221765326a0002c6137dab4b945c0fe9fc539) | 43.66 | 22.10 | 19.11 |
| [gc558 W2A16 Humming](https://huggingface.co/gc558/Qwen4-35B-A3B-G1-OPD-QAD-W2A16-Humming/tree/1f64008ae14173c9d52f6253fa2604191283c80c) | 55.23 | **14.60** | 38.19 |
| [quant-mind SM86 Fast](https://huggingface.co/quant-mind/Qwen4-35B-A3B-SM86-Fast/tree/0864e16f4bd65f5be0978c98f89f0bee08137732) | 61.17 | 20.28 | 38.19 |
| [Qwen3.5 4B AWQ](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit/tree/d3e78b50c727b1f34802f440ca84b25781625352) | 3.76 | 3.06 | 0.00 |
| [Qwen3.5 9B AWQ](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit/tree/e4d2d39cede8c5d1716d824cd843e2889c648083) | 8.45 | 7.42 | 0.00 |

¹ Sum of Safetensors shards, including headers, vision and MTP. The [CSV](payload.csv) accounts for every byte. An earlier conservative check counted only files whose entire contents were language weights. It missed weight matrices in mixed files. For instance, that approach counted 9.09 GiB for Humming. Counting the individual tensors brings the total to 14.60 GiB. These are checkpoint sizes. Loading, repacking and inference can all change peak memory usage.

## What extra RAM could change

[vLLM 0.36.0](https://docs.vllm.ai/en/v0.36.0/features/engram/) supports hosting conditional lookup tables in CPU memory on supported platforms. With the tables elsewhere, the remaining text weights in all seven releases still exceed the GPU limit. More system RAM can help when builds compete with inference for memory, and would make some forms of offload easier.

Some community releases explicitly target a 12 GB card. The [Privoid recipe](https://huggingface.co/Privoid-ai/Qwen4-35B-A3B-12GB-VRAM-GGUF/blob/1f84c1e07a2439689df737223c4513f946c24719/README.md) describes pruning experts, a two-bit GGUF and a lookup table in host memory. The [ctogaurav RTX 3060 recipe](https://huggingface.co/ctogaurav/Qwen4-35B-A3B-RTX3060-12GB-GGUF/blob/3b74402a4dd2fa587aeb42ed3dce34faab4d1eef/README.md) keeps cold experts in host RAM and reads the n-gram table on demand. Neither configuration was used here. We did not test Qwen4 inference or change the installed model.

## Reproduce

The [catalogue](catalogue.json) records the Hub file lengths and counts of tensor names from each checkpoint index. It checks that the index and the Hub list exactly the same files. The totals use individual file lengths because at least one declared index total disagrees with the files.

The [Safetensors header method](https://huggingface.co/docs/safetensors/metadata_parsing) uses HTTP range requests. For every file, read only the eight-byte metadata length. For a single component subtract the complete header from the file length. For a mixed shard, also request just its JSON metadata. Verify that the offsets account for all data without overlap, compare the tensor counts to the index, then add the byte spans by [component](catalogue.py). Across the nine releases, this requires **176 length fields and 28 JSON headers** totaling 15,492,688 bytes. No request includes any tensor value. The reader refuses a full-file response before consuming its body. Only aggregates and mixed-header checksums are stored.

Run from the repository root with Python 3.11 or newer.

```sh
# Offline
python3 -SB hardware/catalogue.py
python3 -SB hardware/payload.py
(cd hardware && python3 -SB -m unittest test_payload)

# Optional network check with the same pinned revisions
python3 -SB hardware/catalogue.py --refresh
python3 -SB hardware/payload.py --refresh
```
