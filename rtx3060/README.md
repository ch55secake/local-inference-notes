# How fast can Rake's 12 GiB RTX 3060 run vLLM?

For the [current chat profiles and first-message measurements](qwen35/warm/README.md), start `bash chat9.sh demo sprint4` from `~/qwen35` on Rake. The [reply viewer](qwen35/warm/compare.html) compares speed and repetition. The [client guide](qwen35/warm/install/README.txt) covers the updated `--quick` flag and `--long`. The results below cover the earlier code experiments.

**Start with the [faster profiles and validation results](FASTER.md).** They use the same 4B model with a compressed draft for new code and either native prompt search or an optional source-matching plugin for edits. The [launcher instructions](FASTER-REPLAY.md) cover Rake and a clean installation. The original measurements below remain the reference for the follow-up.

## Original results

On one warm API stream, the 4-bit [Qwen3-4B-Instruct-2507 model](https://huggingface.co/RedHatAI/Qwen3-4B-Instruct-2507-quantized.w4a16) decoded at **103 tokens/s**. The most useful setting depended on how much of the answer already appeared in the prompt.

- **Editing supplied code** took **4.64 s instead of 23.54 s** across 12 short and medium requests. All twelve responses matched the baseline byte for byte. Eleven made the requested change exactly. One introduced the same typo in both runs.
- **Writing new functions** took **4.77 s instead of 7.79 s** on an initial six prompts using [an EAGLE-3 draft model](https://huggingface.co/taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3). The median decode rate rose from 104 to 173 tokens/s. The short-edit optimization on its own took 7.90 s on these prompts.
- **Reusing context** saved about **643 ms** before the first generated token when the first 1,984 input tokens stayed fixed and the last 64 changed.

These are local, warmed-up measurements. An agent run also spends time on tool calls, failed attempts, network delays and reviewing results. No agent-level speedup is inferred from these numbers.

[Reproduce the runs](REPRODUCE.md) · [Fixed-size measurements](summary.csv) · [Python task times](coding.csv) · [Raw data](results/)

## One request versus many

Each fixed request used 256 input tokens and 128 generated tokens. The single-stream figures are medians of seven runs. The aggregate column is the median of three batches, each with 32 concurrent requests. Prefix caching was disabled. The final column uses the first six short edit tasks separately.

| Model | First token | Decode, one request | Full reply | Total output at 32 requests | Exact edits |
|---|---:|---:|---:|---:|---:|
| SmolLM2-135M Instruct | 14 ms | 541 tok/s | 0.25 s | 7,737 tok/s | 0/6 |
| LFM2.5-1.2B Instruct | 30 ms | 133 tok/s | 0.99 s | 2,095 tok/s | 4/6 |
| Qwen3-4B Instruct, 4-bit | 87 ms | 103 tok/s | 1.32 s | 813 tok/s | 6/6 |

The tiny model reached a median of 12,202 total output tokens/s under the throughput setting with 128 simultaneous requests and grouped streaming. Its median per-stream decode rate at that load was 131 tokens/s. Models use different tokenizers. The rates measure serving behavior, and the edit sample gives a limited cross-check of usefulness.

## Returning a modified copy of a function

The launcher [lean.sh](lean.sh) enables vLLM n-gram speculation. It looks for runs of 3–8 tokens already in the request, proposes up to 12 following tokens, and lets the model verify those proposals. The 4B target still determines accepted output.

| Twelve Python edits | First six | Six longer excerpts | Total | Exact requested edits |
|---|---:|---:|---:|---:|
| Standard 4B server | 4.89 s | 18.65 s | 23.54 s | 11/12 |
| 12 draft tokens, otherwise standard | 1.26 s | 3.36 s | 4.62 s | 11/12 |
| 24 draft tokens, otherwise standard | 1.40 s | 3.26 s | 4.66 s | 11/12 |
| 12 draft tokens, smaller memory reservation | 1.28 s | 3.36 s | 4.64 s | 11/12 |

The smaller profile processed 2,276 output tokens across the twelve sequential calls. Every response reported zero cached prefix tokens. The same target model typo changed `e2e_ms` to `e2_ee_ms` during a requested variable rename. See the [per-request comparison](pairs-qcontrol-qlean.csv) and [longer inputs](fresh.json).

A [repeat on the SSD](pairs-qmatch-qleanb.csv) with active builds took 4.71 s against a 23.58 s control using the same concurrency and batch limits, or 5.00× faster. The 12 replies again matched in full. The 0.60 GPU memory setting peaked at [6,337 MiB in this run](results/qleanb-gpu.csv). Loading the weights took 25 seconds on that busy launch. Keeping the server warm matters for latency.

This test deliberately returns full snippets with localized changes. A short diff, a tool call, or a substantially rewritten function may contain few reusable runs. The 24-token setting took 10.70 s on the first six new functions, compared with 7.89 s for 12 draft tokens. The 12-token result is the better mixed choice among those two.

## Writing new functions

[generate.sh](generate.sh) runs the same target model with a companion model that proposes a few tokens for verification. The draft added 0.42 GiB of model weights. A second test used the same scheduling parameters for the baseline and all draft lengths. It included six further prompts and ran while Rake was also handling builds.

| Draft proposal | First six functions | 11 requests excluding the parser | Median decode on the 11 | Seven identical replies across all runs |
|---|---:|---:|---:|---:|
| No draft | 7.88 s | 17.14 s | 103 tok/s | 8.63 s |
| Two tokens | 4.89 s | 11.42 s | 163 tok/s | 5.45 s |
| Three tokens | 4.77 s | 11.37 s | 164 tok/s | 5.41 s |
| Three tokens, repeat | 4.83 s | 11.46 s | 165 tok/s | 5.47 s |
| Five tokens | 5.62 s | 13.50 s | 150 tok/s | 5.88 s |

Across the 11 requests that finished within the cap, the three-token repeat saved 33% of the total time. In the seven tasks where every configuration returned exactly the same text, the matched baseline took 8.63 s and the three-token repeat took 5.47 s. The two- and three-token results were close. Three is a reasonable working setting, with no evidence for a universal optimum. Comparing the first three-token run directly to the matched baseline, eight of the eleven replies were byte-identical and nine had the same Python syntax tree. Seven responses stayed byte-identical across every setting in the table. The first three-token run preceded the later Rust builds. Host load varied in the remaining runs. Differences of a few percent may reflect that variation.

**Why separate the duration parser?** On this request the model kept rewriting its answer. The baseline and the two- and three-token runs all hit the 1,536-token cap. The five-token run ended after 701 tokens and asserted that 3 hours and 15 minutes equal 1,350 seconds. The correct value is 11,700 seconds. Including this prompt would make the five-token run look fastest by rewarding a shorter failed answer. The exclusion is post hoc and applies equally to all settings. All twelve requests and the capped outputs remain in the [sweep data](generation.csv) and [per-prompt comparison](pairs-qmatch-qe3b.csv).

The two measured optimizations use different speculative methods. Their speedups cannot be multiplied. Switching models or restarting the server for individual calls would also incur startup delay. Choose a profile for the workload you expect to leave running.

## Reusing the beginning of the prompt

The target received 2,048 tokens and generated 128 tokens for each timed request. The observed API cache counters agreed with the intended shared lengths. Cold and half-shared trials have three measured repetitions apiece. The matched comparison with 1,984 shared tokens has five per setting.

| Cache condition | Time to first token | Total request time | Decode |
|---|---:|---:|---:|
| Cache on, zero tokens shared | 682 ms | 2.06 s | 92 tok/s |
| Cache on, 1,024 tokens reused | 358 ms | 1.73 s | 93 tok/s |
| Cache off, 1,984 tokens shared | 678 ms | 2.05 s | 92 tok/s |
| Cache on, 1,984 tokens reused | 35 ms | 1.41 s | 93 tok/s |

Prefix caching sped up reading the prompt. The near-constant decode rate explains why a 19-fold first-token difference translated into a 31% reduction in total time.

## Limits

The Python workloads are small, hand-written tests. Each task is timed from request to completion, including in-memory streamed response handling. The fixed-length synthetic traces contain random input token IDs. Some of their generated sequences are highly repetitive, which favors speculative decoding. Headline speculative results use Python requests that ended before the output limit. Initialization is excluded. It took tens of seconds and sometimes over a minute, particularly with other jobs running. The [host measurements](load.csv) cover the final sweeps.

The edit check compares Python syntax trees against the expected replacement. New-code comparisons check text and syntax consistency across runs. None executes model-generated code or certifies correctness. For example, a rotation function came with a wrong assertion about negative rotation even though the function itself implemented that rotation. A speed advantage on this GPU gives no direct estimate for hosted frontier models.
