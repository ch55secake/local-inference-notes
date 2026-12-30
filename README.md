# Local Inference Notes

**Single-stream Qwen on one 12 GiB RTX 3060.** These experiments measure time to the first word, how quickly the rest arrives and whether the answer survives a speed change. All production-style timings use a local vLLM endpoint. No model weights are included.

[Explore the traces](explorer.html) · [Reproduce the results](#replay-on-a-laptop) · [Use the client](#on-the-gpu-host) · [Check model fit](hardware/README.md)

## What to use

| Workload | Setting tested | Observed result |
|---|---|---|
| Everyday messages | Sprint 4B, normal verification, four drafts | [202.7 tok/s including the wait](rtx3060/qwen35/stride/README.md#ordinary-chat) over 30 naturally stopped replies. Median first text was 33.8 ms. |
| Return an edited function | Greedy, instruction last, six drafts | [24/24 faster](vocabulary/README.md) than four on a warm repeat. Every reply stayed identical. 18/24 edits were exact. |
| A longer input | Time prefill separately | [1,024 input tokens](rtx3060/qwen35/stride/README.md#time-to-first-text) took 330 ms of prefill and 340 ms to first text. Four thousand took 1.31 s and 1.32 s. |
| First request after startup | Wait for all readiness probes | [The first normal request](rtx3060/qwen35/warm/README.md#where-the-33-seconds-went) once waited 14.28 seconds. The repeat waited 34 ms. Priming moves that work into startup. |
| Qwen4 | Check the complete footprint | [Three 4-bit releases](hardware/README.md) each have at least 14.8 GiB of text-only shards before runtime memory. Extra system RAM leaves the 12 GiB GPU limit in place. |

Sprint uses a quantized output projection and recomputes the top 64 scores from the original weights. Normal verification checks every proposal against **that** target. The output can still differ from a full-precision output head. The historical `--quick` mode relaxes verification and can produce plausible errors or repeated paragraphs. Read [the actual answers](rtx3060/qwen35/warm/compare.html) before comparing headline rates.

## Why coding and chat behave differently

A model returning a whole function has to reproduce names and indentation that are rare in English. In 24 new edits, **650 of 661 missing token occurrences were present in the prompt**. The [verification analysis](vocabulary/README.md#why-the-vocabulary-matters) connects those omissions to the measured stream. The [holdout](vocabulary/holdout.csv) also covers original code and everyday prose, where adding prompt tokens helped much less.

## Replay on a laptop

Open [explorer.html](explorer.html) from a local checkout. It works offline with no server. Select a comparison, search by prompt, move across the plot to read both token counts and open the text below it. The numbers at the top cover the whole comparison. The plot follows one selected request.

```sh
python3 -SB scripts/verify.py
```

Use Python 3.11 or newer and Bash. This command checks the evidence, regenerates tables and the explorer in temporary directories, and compares both clients against the [installed inventory](provenance/README.md). The [vocabulary replay guide](vocabulary/REPLAY.md) includes the token-ID checks.

## On the GPU host

The [chat client](rtx3060/qwen35/stride/CHAT.md) is a version-specific research tool for Linux, vLLM 0.36.0, the measured [4B checkpoint](rtx3060/qwen35/warm/models.json) and a systemd user session. The following commands assume a prepared installation. Use two terminals. Only start a server if the GPU is free.

```sh
cd ~/qwen35/stride
bash chat9.sh demo
```

```sh
cd ~/qwen35/stride
python3 -SB status9.py demo --wait --memory
printf '%s\n' 'Explain why clouds look flat underneath.' | python3 -SB ask9.py demo --gaps
```

For a separate copy of the scripts, run `python3 -SB scripts/export_chat.py /path/to/qwen35.zip` from the repository. The [installation notes](rtx3060/qwen35/warm/REPLAY.md) cover the dependencies and model staging on the GPU host. The ZIP excludes the runtime, private endpoint files and model. The [launcher](rtx3060/qwen35/warm/install/serve.sh) binds to loopback.

## Study index

| Question | Evidence |
|---|---|
| Can the draft use the identifiers in the input? | [Vocabulary and block endings](vocabulary/README.md) · [Fresh prompts](vocabulary/fresh.json) |
| How many tokens should the model propose? | [Draft length and instruction placement](rtx3060/qwen35/stride/README.md) · [33 runs](rtx3060/qwen35/stride/REPLAY.md) |
| Can we make first use predictable? | [Warmup and the 4B projection](rtx3060/qwen35/warm/README.md) · [Timing data](rtx3060/qwen35/warm/requests.csv) |
| Why is the first word slow after idle time? | [Process counters and library residency](residency/README.md) · [Idle probes](residency/idle.csv) |
| What causes gaps in streaming? | [9B under host memory pressure](rtx3060/qwen35/latency/README.md) · [Stalls](rtx3060/qwen35/latency/stalls.csv) |
| How much does output scoring matter? | [4B and 9B](rtx3060/qwen35/boost/README.md) · [9B sweep](rtx3060/qwen35/speed/README.md) |
| What did the earlier models teach us? | [Qwen3.5 baseline](rtx3060/qwen35/README.md) · [Ordinary messages](rtx3060/prose/README.md) · [Copy-heavy code edits](rtx3060/FASTER.md) |

**Author** &nbsp; ch55secake<br>
**Research assistance** &nbsp; Codex

[Sources and licenses](rtx3060/qwen35/warm/SOURCES.md) · [HyperQwen ID list](vocabulary/vendor/README.md) · [Files and provenance](provenance/README.md)
