# Local Inference Notes

**How fast can one 12 GiB RTX 3060 answer a single request?** We measure Qwen through vLLM, from command launch to the last token, and check what happens to the output. The archive includes scripts, traces, an offline explorer and the papers. No model weights are included.

[Code editing](pdf/01-prompt-vocabulary.pdf) · [Command latency](pdf/02-command-latency.pdf) · [Explore the traces](explorer.html) · [Replay](#replay-on-a-laptop) · [Use the client](#on-the-gpu-host) · [Check model fit](hardware/README.md)

## A missing token can end a draft

When Qwen rewrites a Python function, the input already contains many names and symbols it will need. Letting the draft model propose those tokens reduced total time on 24 edits by **19.3%**. Changing its fixed list as well saved **19.7%**. Every answer stayed identical, including the six incorrect edits.

[![A comparison of four draft lists on the same 24 edits. Total time fell from 19.78 to 15.88 seconds.](explorer/edits.svg)](vocabulary/README.md)

For [new code](explorer.html#code/1), switching to a list derived from model output saved **14.3%** on 12 prompts. Five pairs reached their length cap. For [everyday messages](explorer.html#messages/1), the timing difference was inconclusive. These results use one in-process engine. The installed chat client is a separate HTTP control.

[GPU results](vocabulary/README.md) · [Raw token IDs and timings](vocabulary/data/lists/) · [LaTeX source](paper/README.md)

## What to use

| Workload | Setting tested | Observed result |
|---|---|---|
| Everyday messages | Sprint 4B, normal verification, four drafts | [202.7 tok/s including the wait](rtx3060/qwen35/stride/README.md#ordinary-chat) over 30 naturally stopped replies. Median first text was 33.8 ms. |
| Return an edited function | Greedy, instruction last, six drafts on the installed client | [24/24 faster](vocabulary/README.md#independent-http-control) than four on a warm repeat. Every reply stayed identical. 18/24 edits were exact. |
| A longer input | Time prefill separately | [1,024 input tokens](rtx3060/qwen35/stride/README.md#time-to-first-text) took 330 ms of prefill and 340 ms to first text. Four thousand took 1.31 s and 1.32 s. |
| First request after startup | Wait for all readiness probes | [The first normal request](rtx3060/qwen35/warm/README.md#where-the-33-seconds-went) once waited 14.28 seconds. The repeat waited 34 ms. Priming moves that work into startup. |
| Qwen4 | Check the complete footprint | [Seven Qwen4 releases](hardware/README.md) need at least 14.60 GiB for the language weights alone, even after separating the lookup tables. Extra system RAM leaves the 12 GiB GPU limit in place. |

Sprint uses a quantized output projection and recomputes the top 64 scores from the original weights. Normal verification checks every proposal against **that** target. The output can still differ from a full-precision output head. The historical `--quick` mode relaxes verification and can produce plausible errors or repeated paragraphs. Read [the actual answers](rtx3060/qwen35/warm/compare.html) before comparing headline rates.

## Replay on a laptop

Open [explorer.html](explorer.html) from a local checkout. It works offline with no server. Select a comparison, search by prompt and move across the plot to read both token counts. The top figures summarize the whole comparison. In the first study, select **Only missed edits** to see the [lines that differ from the reference](explorer.html#edits/7). Select **Next forced end** to inspect a token the drafter could not propose.

```sh
python3 -SB scripts/verify.py
```

Use Python 3.11 or newer and Bash. This command checks the evidence, regenerates tables and the explorer in temporary directories, and compares both clients against the [installed inventory](provenance/README.md). The [vocabulary replay guide](vocabulary/REPLAY.md) includes the token-ID checks. To exercise the explorer in a browser, run `python3 -B explorer/check_page.py` with Playwright and its Chromium executable installed. Set `BROWSER_BIN` to use an existing Chromium binary.

To bundle a clean Git checkout, run `python3 -SB scripts/export_kit.py ../my-inference-kit` with a new destination outside the repository. The exporter checks the full replay from the extracted commit and writes a source ZIP, the client ZIPs, the PDFs and SHA-256 checksums. The [provenance notes](provenance/README.md) describe the files copied from the serving host.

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
printf '%s\n' 'def size(n=8):' '    return n' | python3 -SB ask9.py demo --edit 'Change the default to 12.' --gaps
```

For a separate copy of the scripts, run `python3 -SB scripts/export_chat.py /path/to/qwen35.zip` from the repository. The [installation notes](rtx3060/qwen35/warm/REPLAY.md) cover the dependencies and model staging on the GPU host. The ZIP excludes the runtime, private endpoint files and model. The [launcher](rtx3060/qwen35/warm/install/serve.sh) binds to loopback.

For a series of messages, keep `python3 -SB ask9.py demo --interactive` open. For separate shell commands, the [optional Go client](client/README.md) cut the median wait for first text from **73.9 to 35.5 ms**. All 60 short pairs returned identical replies on the same server. Both clients spent about 26 ms in prefill.

[![Median wait from a fresh command or an open client to visible text on 28 longer messages](client/latency.svg)](client/README.md)

On the [28 longer messages](client/open_cases.csv), keeping Python open got the first text in **33.4 ms** at the median. This was as quick as the open Go client. For the same 495-token cheese essay, moving from a fresh Python command to a fresh Go command saved 52 ms over the whole response.

## Study index

| Question | Evidence |
|---|---|
| Can the draft use the identifiers in the input? | [Vocabulary and block endings](vocabulary/README.md) · [Fresh prompts](vocabulary/fresh.json) |
| How much of the delay comes from the command? | [Python and Go](client/README.md) · [Matched command timings](client/paired.csv) |
| How many tokens should the model propose? | [Draft length and instruction placement](rtx3060/qwen35/stride/README.md) · [33 runs](rtx3060/qwen35/stride/REPLAY.md) |
| Can we make first use predictable? | [Warmup and the 4B projection](rtx3060/qwen35/warm/README.md) · [Timing data](rtx3060/qwen35/warm/requests.csv) |
| Why is the first word slow after idle time? | [Process counters and library residency](residency/README.md) · [Idle probes](residency/idle.csv) |
| What causes gaps in streaming? | [9B under host memory pressure](rtx3060/qwen35/latency/README.md) · [Stalls](rtx3060/qwen35/latency/stalls.csv) |
| How much does output scoring matter? | [4B and 9B](rtx3060/qwen35/boost/README.md) · [9B sweep](rtx3060/qwen35/speed/README.md) |
| What did the earlier models teach us? | [Qwen3.5 baseline](rtx3060/qwen35/README.md) · [Ordinary messages](rtx3060/prose/README.md) · [Copy-heavy code edits](rtx3060/FASTER.md) |

**Author** &nbsp; ch55secake<br>
**Research assistance** &nbsp; Codex

[Sources and licenses](rtx3060/qwen35/warm/SOURCES.md) · [HyperQwen ID list](vocabulary/vendor/README.md) · [Files and provenance](provenance/README.md)
