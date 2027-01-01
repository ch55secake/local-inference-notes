# Long context on one RTX 3060

[Open the offline explorer](explorer.html) · [Read the paper](../pdf/05-long-context.pdf) · [Run the chat client](CHAT.md) · [Inspect request traces](data/)

The earlier chat service had room for 4,096 tokens. The BF16 service in Paper 05 holds **131,072 tokens** on the same 12 GiB GPU and keeps the attention cache in BF16. A separate experimental service holds **262,144 tokens** using an 8-bit cache. Input, chat template, history and output share that limit.

To reproduce this paper use `~/qwen35/long`. For everyday use, see the [current default](../README.md#on-the-gpu-host). A warm server answered 30 short prompts at **205.8 tokens/s** overall. The original 4K service averaged 203.6. The longer service generated more text and took 40.48 seconds in total, compared with 38.84 seconds before. There is little reason to switch for short-message speed alone.

## What a long input costs

Each row starts with an uncached deployment log and a question about the middle. Two different questions ask for tickets near the beginning and end. A fourth request asks for an engineering note. We time one request at a time with the model already loaded.

| Input tokens | Server prefill | First text | Next question¹ | Writing² | Tickets |
|---:|---:|---:|---:|---:|---:|
| 3,072 | 0.99 s | 1.00 s | 112 ms | 189.9 tok/s | 3/3 |
| 8,192 | 2.88 s | 2.91 s | 128 ms | 170.0 tok/s | 3/3 |
| 16,384 | 6.21 s | 6.25 s | 153 ms | 169.4 tok/s | 3/3 |
| 32,768 | 14.16 s | 14.22 s | 187 ms | 128.9 tok/s | 3/3 |
| 65,536 | 35.52 s | 35.63 s | 255 ms | 104.8 tok/s | 3/3 |
| 130,048 | 98.14 s | 98.36 s | 401 ms | 69.1 tok/s | 3/3 |

¹ Median time to first visible text for the two follow-ups, each one token shorter than the first prompt. These logs happen to end near convenient cache boundaries. A file that diverges earlier can cost more. The client still sends its whole input over loopback.

² Streaming rate after excluding the first chunk, with a writing prompt seven tokens longer than the first one. At 65,536 the note hit the 512-token cap. Other notes here stopped naturally. Long notes have different wording across settings. [Compare streaming and overall rates](windows.csv).

A three-turn conversation with the actual previous replies retained also retrieved six of six tickets across 8K and 32K inputs. [Turn timings and the original cheese prompt](interactions.csv) · [Generated text](data/aligned/essay.trace)

## Why the second question improved

[Automatic prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) can save most of a read when the input starts with the same tokens. Qwen3.5 also has recurrent layers. The [hybrid cache](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/) needs a usable saved state before the first changed token. A state after the first question already includes the words of that question.

The [client](dialog.py) can tell vLLM approximately how much of a request belongs to a changing question. The [scheduler hook](junction.py) asks for a checkpoint on the last usable physical page of the stable part. It leaves a sufficient existing tail alone. It only affects writes. Token matching, the blocks considered a hit and the returned count are still decided by vLLM. A failed length query falls back to the usual behavior. History, file contents and cache state stay local.

In a [development test](branches.csv), one early approach made the first follow-up worse. Saving at a nominal 64-token boundary yielded three hits in twelve cases. Aligning to a physical page and checking whether an existing tail already sufficed yielded twelve. Every version returned the correct changed value after editing a ticket in the middle of the file, then the old value after reverting it.

We then [drew twelve new files](holdout.py) and isolated just the hint on the same server. The two conditions had separate cache salts, identical prompts and answer keys, and alternated order. Every initial request had zero reused tokens.

| Setting | First follow-up hits | Median first read | Median next question | Both questions, all files | Correct |
|---|---:|---:|---:|---:|---:|
| No hint | 2/12 | 3.006 s | 2.911 s | 66.00 s | 24/24 |
| File hint | 12/12 | 3.009 s | 0.134 s | 37.51 s | 24/24 |

The **43.2% total saving** includes the extra tokenizer call. A 95% paired bootstrap interval over these synthetic files was 36.6–46.6%. When the normal cache already worked, the hint cost about 2 ms on the follow-up. [All twelve pairs](holdout.csv) · [Aggregate](paired.csv) · [Trace](data/aligned/holdout.trace)

For a [94,117-byte bundle of 18 Python files](codebook.py), the second through ninth requests reached first text in a median **163 ms** in the mixed service and **211 ms** in the FA2 comparison. The first request took about eleven seconds on both. Both produced seven of nine required answers as standalone lines. One answer had extra prose and another hit the output limit. These two profiles also differ in kernel and cache match size. [Per-question data](books.csv) · [Complete mixed transcript](data/aligned/book.json)

## How much the attention backend matters

[The mixed backend](mixed.py) uses FlashAttention 2 for prompt chunks and Triton for short queries, including speculative verification. Both read the same paged BF16 keys and values. It uses the installed vLLM interface without modifying the virtual environment. Unsupported geometry fails closed.

| Exact transcription | FA2 | Mixed | Ratio |
|---|---:|---:|---:|
| 166 input tokens | 397.7 tok/s | 401.2 tok/s | 1.01× |
| 8,329 input tokens | 262.9 tok/s | 355.9 tok/s | 1.35× |
| 32,905 input tokens | 129.6 tok/s | 266.1 tok/s | 2.05× |

The input, greedy output, scheduler settings, default cache granularity and memory fraction match. Each row pools **two runs** at four proposals, both returning the same 123 tokens. At 32,905 input tokens the second request finished in 602 ms versus 1,057 ms. Copying is easier to predict than fresh writing. [Both widths and individual timings](copies.csv)

We tried an additional [Triton launch experiment](tiles.py) on SM86. One five-query kernel improved by 17.8% at 32K but took 15.3% longer at 1,536 tokens. In the whole service, transcription reached 274.3 tokens/s at 32,905, normal chat averaged 205.0 and several shorter writing samples slowed. This experiment also used finer matching. We kept it out of the recommended service. [All kernel settings](kernels.csv) · [Chat totals](chats.csv)

## The optional larger window

The [model card](https://huggingface.co/Qwen/Qwen3.5-4B) lists a 262,144-token window. The 8-bit cache stores a separate scale per token and head. It changes arithmetic and may affect outputs. The original 8-bit test took **558.15 seconds** to first text on 260,096 tokens. Follow-up first text took 3.61 seconds at the median. A 192-token note streamed at 35.9 tokens/s. All three tickets were correct.

The installed 8-bit setup reached first text in **314.61 seconds** on the same 260,096-token prompt, down 43.6%. This is a one-run comparison per setup. Follow-ups reused 260,032 tokens and took a median **833 ms**. The note streamed at 36.9 tokens/s and hit the same 192-token cap. All three tickets were correct. The backend, cache matching, number of capture slots and memory fraction changed together. [Original](data/int8a/native.trace) · [Revised](data/expanded/native.trace)

The revised service used up to 11,417 MiB of VRAM during the 260K trial. The driver reported 506 MiB free at the minimum. Temperature peaked at 77.91 °C. No sample reported software thermal slowdown. On the source bundle it got seven of nine required lines and took a median 261 ms to first text after the initial question. The smaller BF16 profile is a better choice when the input fits.

On the same twelve file pairs, the hint increased follow-up hits on the larger service from 4 to 12, with all 48 answers correct. Total time fell from 59.85 to 39.33 seconds, a 34.3% reduction. This reuses the BF16 evaluation files. [The 8-bit pairs](holdout_int8.csv) · [Paired summary](paired_int8.csv)

The optional service uses [a temporary BF16 workspace](unpack.py) for one attention layer at a time. Its [prefill backend](int8.py) gathers the current sequence's INT8 pages in logical order and runs FlashAttention 2 over the expanded values. Decoding uses the 8-bit cache directly. The gather matched a direct FP32 product with BF16 rounding across [36 GPU checks](data/checkpack/timing.jsonl), covering page boundaries, non-contiguous layouts, shuffled pages and untouched tails. This checks the gather itself. Different attention kernels can still produce different replies.

## Installation and limits

Use [the two-terminal guide](CHAT.md) for a prepared Linux host. The older `stride` installation is independent. The [checkpoint manifest](../rtx3060/qwen35/warm/models.json) and [dependency instructions](../rtx3060/qwen35/warm/REPLAY.md) describe the parent installation. Both launchers need one free GPU, a direct systemd user session, and vLLM 0.36.0. The plugins depend on private interfaces. Run only one service at a time.

```sh
python3 -SB scripts/export_long.py /tmp/long.zip --long
python3 -SB scripts/export_long.py /tmp/extended.zip --extended
```

Extract the chosen ZIP under `~/qwen35` on the host. Use a fresh directory. The archive omits weights, virtual environments, runtime secrets and compiler caches. Use `~/qwen35/extended` in place of `~/qwen35/long` for the experimental setup. The client prints the input size and reused token count with `--gaps`. Start a new client after changing a file.

The measured device had 12 GiB of VRAM and the host had 16 GiB of RAM. The BF16 long sweep peaked at 11,369 MiB in use with 554 MiB free according to the driver. Its accounting excludes some reserved memory. [Half-second GPU samples and peak readings](telemetry.csv). The service uses no host or SSD weight offload. GPU caches are ephemeral and can be evicted. Context capacity is shared across requests.

All timing trials here use the same AWQ checkpoint with the [Sprint approximate output scorer](../projection/README.md), block verification and thinking disabled. Each probe checks the draft and verification counters. Sampling is sensitive to small changes in the logits. At equal seeds the recommended service returned eight of the original 30 short messages verbatim. The two versions ran different amounts of output. [Short correctness checks](audits.csv) cover 30 tasks at two seeds. The 37/60 score is a reason to verify advice and code. This study does not establish equivalent long-document reasoning.

## Replay

For an offline replay on Python 3.11 or newer, use the repository root.

```sh
python3 -SB context/report.py
python3 -SB context/view.py
python3 -SB paper/windows.py
python3 -SB scripts/verify.py
```

The optional browser check is `python3 -B context/check_view.py` with Playwright and Chromium installed. Set `BROWSER_BIN` to point to an existing Chromium executable.

For a GPU run, use a fresh client directory and an already prepared installation. Build from the repository on the Linux GPU host, then launch the desired service. From the second terminal change to that directory and use the repository's absolute path to the [benchmark driver](bench.py).

```sh
python3 -SB context/build.py ~/qwen35/study --profile aligned
cd ~/qwen35/study
bash chat9.sh study
```

```sh
cd ~/qwen35/study
python3 -SB status9.py study --wait --memory
python3 -SB /path/to/local-inference-notes/context/bench.py study ~/results-study short long paired source audit dialog width
bash stop.sh study
```

Use an unused output directory and keep other clients disconnected. For an independent cold file measurement restart the server or use a different file and cache salt. Timing, compilation, sampling and thermal conditions can vary. The driver primes the server before its selected suites. Synthetic log generation uses the local tokenizer to obtain an exact input length.

| Profile used with `--profile` | Purpose | Suites |
|---|---|---|
| `fa2` | First 131K baseline, four slots and 0.91 memory fraction | `short long` |
| `fi`, `triton` | Single-backend alternatives at 0.88 | `short` |
| `control`, `mix3` | Matched FA2 and mixed five-slot comparison, normal matching | `copy audit source` and `short no-hint` for mixed |
| `fine`, `coarse` | Earlier checkpoint rules, without diagnostic printing | `branch` |
| `aligned` | Mixed BF16 service used in Paper 05 | `short long branch paired source audit dialog width` |
| `tuned` | Optional wider verification tile | `short copy audit` |
| `int8a` | First INT8 configuration, four slots and 0.89 | `short native audit` |
| `expanded` | Temporary layer expansion, five slots and 0.84 | `short native audit paired source` |

The original 4K comparison uses the [Stride builder and benchmark](../rtx3060/qwen35/stride/README.md) at width four. In the trials, some suites ran in a different order or a separate process. The first single-backend sweeps used the old CLI with equivalent engine flags. The mixed profile ID `mix3` records that three proposals became selectable. The default remained four. Kernel timings use [scan.py](scan.py) and the gather check uses [check_unpack.py](check_unpack.py), both with the GPU otherwise idle and the same vLLM environment. [Sources and terms](../rtx3060/qwen35/warm/SOURCES.md).
