# Local Inference Notes

**How fast can one 12 GiB RTX 3060 answer a single request?** We measure Qwen3.5 through vLLM, from command launch to the last token, and check what happens to the output.

| Workload on a warm 4B model | Tokens/s overall | Median first text | What came back |
|---|---:|---:|---|
| [Everyday messages](rtx3060/qwen35/stride/README.md#ordinary-chat) | **203** | 34 ms | All 30 replies stopped naturally |
| [Returning a function with a small edit](lookup/WIDE.md#all-64-functions) | **553** | 114 ms | 50 of 64 functions matched the requested change exactly |

Each row measures one stream, including the initial wait. Chat uses the HTTP service and Sprint's approximate output scores. The editor runs in process with the checkpoint's original output layer. It can reuse unchanged code from the prompt. Neither rate includes model loading.

**Start here** &nbsp; [Compare first reads and follow-ups](context/explorer.html) · [Read the cheese essay with all four client timings](explorer.html#command/25) · [Watch a function change one token at a time](explorer.html#copy/1/118) · [Choose a setting](#what-to-use)

The archive includes code, timing traces, model replies and the papers. Open `explorer.html` locally to use the interactive comparisons offline. No model weights are included.

**Papers** &nbsp; [Draft vocabulary](pdf/01-prompt-vocabulary.pdf) · [Command latency](pdf/02-command-latency.pdf) · [Copying code](pdf/03-source-proposals.pdf) · [Scoring costs](pdf/04-scoring-costs.pdf) · [Long context](pdf/05-long-context.pdf)

**Tools** &nbsp; [Explore the traces](explorer.html) · [Replay](#replay-on-a-laptop) · [Use the client](#on-the-gpu-host) · [Check model fit](hardware/README.md)

## How long until the next answer?

The new [chat service](context/CHAT.md) expands the window from 4,096 to **131,072 tokens** on one 12 GiB card. It keeps the attention cache in BF16. The optional 262,144-token service uses an 8-bit cache. Both keep the model on the GPU.

| First input | First text | Different question on the same file | Writing after the read |
|---:|---:|---:|---:|
| 8,192 tokens | 2.91 s | 128 ms | 170 tok/s |
| 32,768 tokens | 14.22 s | 187 ms | 129 tok/s |
| 130,048 tokens | 98.36 s | 401 ms | 69 tok/s |
| 260,096 tokens, optional INT8 | 314.61 s | 833 ms | 37 tok/s |

The last row uses [a different cache precision](context/README.md#the-optional-larger-window) and a shorter writing cap. The two follow-ups per file ask about different release tickets. Writing speed measures a separate streamed answer after the first chunk. On 30 short messages the new service averaged **206 tok/s overall**. It wrote more than the old service and took slightly longer in total.

A different question can prevent the model from reusing a large file. On twelve fresh files, a hint about where to save state let the first follow-up reuse work on **12 of 12** files, up from 2. Both questions together took **43% less time** across the sample. All 48 answers were correct.

[Explore each size](context/explorer.html) · [See all twelve pairs](context/holdout.csv) · [Compare identical output](context/copies.csv) · [Methods and limitations](context/README.md) · [Paper](pdf/05-long-context.pdf)

## How much does Sprint change an answer?

A [within-engine comparison](projection/README.md) kept the draft model and the four proposals per step fixed. Switching from the original output layer to Sprint raised the writing rate from **176 to 211 tokens/s**. The 41 pairs with matching token IDs all finished earlier. Seven of 48 writing pairs changed even with the same seed. Both routes answered the same 36 of 60 short checks correctly.

[Same answer, sooner](explorer.html#heads/1) · [A longer answer that took more time](explorer.html#heads/24) · [First difference at token 983](explorer.html#heads/40) · [Trying six proposals](explorer.html#sprint6/1)

Both scorers picked the same leading token on [4,182 positions in short probes](projection/README.md#same-top-token-different-probabilities), yet some other probabilities changed. This helps explain why checking each proposal can preserve a greedy answer while a sampled answer can still change.

### Why did the first word take 20 seconds?

On one warm request the GPU reported **0% utilization in 38 of 39 readings** before any text arrived. The process recorded 111 major page faults. The same prompt and settings produced the same 130 tokens on the second pass, with first text after 73.5 ms. The evidence points to a host delay. It cannot tell us how much more RAM would save.

[Compare the two waits](explorer.html#stalls/1) · [A second stall on Sprint](explorer.html#stalls/28) · [Storage reads and GPU activity](projection/README.md#two-long-waits-on-a-warm-model)

## When the answer is already in the prompt

The [editor](lookup/EDITOR.md) defaults to weighted lookup with 15 proposals per round. On 48 Python, eight Go and eight JavaScript functions, Qwen3.5-4B AWQ returned 34,510 tokens over two passes in 62.45 seconds. All four copy settings gave identical token IDs, including the 14 mistakes in each pass.

[Inspect the one Go miss](explorer.html#align/11) · [Compare 15 and 19 proposals](explorer.html#wide/5) · [All four routes](lookup/WIDE.md#all-64-functions) · [Export the editor](lookup/WIDE.md#reproduce)

### How we chose the settings

To change one line in a function, a coding assistant can spend most of its time reproducing the lines that stay the same. We let the GPU look for a matching stretch of source and propose the next eight tokens. Qwen checked the proposal and made the final decision at each position.

[![Elapsed time over two passes through 24 functions. Neural drafting took 52.06 seconds with four proposals and 35.42 with eight and prompt adaptation. Native lookup took 27.75 seconds and weighted lookup took 27.21.](explorer/copy.svg)](lookup/README.md)

On 24 new functions, **vLLM's built-in lookup saved 21.6%** against the eight-token neural draft. Our weighted lookup saved **23.2%**. The difference between the two copy rules was inconclusive. All four settings generated the same 13,354 tokens over two passes. The model got 17 of the 24 edits exactly right. It missed five of the six renames.

[Watch 72 become 54](explorer.html#copy/1/118) · [Inspect a failed rename](explorer.html#copy/2) · [Why copying helped](lookup/README.md#which-part-got-faster) · [Try the terminal](vocabulary/TERMINAL.md#copy-a-likely-continuation-for-edits)

In a separate [384-request trial](lookup/ORIGINAL.md) with the original output projection, increasing the weighted proposals from eight to fifteen cut time by **22.5%** on the same 24 functions. [One function diverged at token 183](explorer.html#single/2/183) compared with one-token generation. Both versions missed the edit.

On [16 Go and JavaScript functions](lookup/WIDE.md), weighted lookup at 15 saved **9.0%** against native lookup at the same length. Both completed 15 of 16 edits correctly. Proposing 19 at once gave no clear gain. These comparisons took place in the same process. The percentages across studies have different baselines.

## A missing token can end a draft

When Qwen rewrites a Python function, the input already contains many names and symbols it will need. Letting the draft model propose those tokens reduced total time on 24 edits by **19.3%**. Changing its fixed list as well saved **19.7%**. Every answer stayed identical, including the six incorrect edits.

The [four-list comparison](explorer/edits.svg) holds the number of proposals fixed. In a [separate test on those same edits](vocabulary/LENGTHS.md), using the input and proposing eight tokens saved 27.2% against the existing six-token edit setting.

For [new code](explorer.html#code/1), switching to a list derived from model output saved **14.3%** on 12 prompts. Five pairs reached their length cap. For [everyday messages](explorer.html#messages/1), the timing difference was inconclusive. These results use one in-process engine. The installed chat client is a separate HTTP control.

[GPU results](vocabulary/README.md) · [Raw token IDs and timings](vocabulary/data/lists/) · [LaTeX source](paper/README.md)

## What to use

**For chat on the existing server, leave the Python client open.** On 28 messages the median wait for first text fell from 75.7 to 33.4 ms. A fresh Go command took 35.6 ms. All four client configurations returned identical replies. Try [the cheese essay](explorer.html#command/25) and switch from **First text** to **Full reply** to see how little that saves on a long answer.

| Workload | Setting tested | Observed result |
|---|---|---|
| Everyday messages | Sprint 4B, normal verification, four drafts | [202.7 tok/s including the wait](rtx3060/qwen35/stride/README.md#ordinary-chat) over 30 naturally stopped replies. Median first text was 33.8 ms. |
| Edit an existing function | [Standalone editor](lookup/EDITOR.md), weighted lookup at 15 | [552.6 tok/s overall](lookup/wide_aggregate.csv) on the 64 functions. Review the diff before applying. The GPU must be free to launch this separate tool. |
| Chat and edit in one terminal | [Foreground terminal](vocabulary/TERMINAL.md), `--interactive --copy native` | [481 tok/s overall](lookup/README.md) on 24 Python edits. Use `:edit` and a specific instruction. |
| Edit through the installed HTTP client | Greedy, instruction last, six drafts with `--edit` | [24/24 faster](vocabulary/README.md#independent-http-control) than four on a warm repeat. Every reply stayed identical. 18/24 edits were exact. |
| Chat about a file | [Long context](context/CHAT.md), `--context FILE --chat --gaps` | The first read of 18 Python files took 11.07 s. Eight independent follow-ups with the same file took a median 163 ms to first text. |
| A longer input | Time prefill separately | [1,024 input tokens](rtx3060/qwen35/stride/README.md#time-to-first-text) took 330 ms of prefill and 340 ms to first text. Four thousand took 1.31 s and 1.32 s. |
| First request after startup | Wait for all readiness probes | [The first normal request](rtx3060/qwen35/warm/README.md#where-the-33-seconds-went) once waited 14.28 seconds. The repeat waited 34 ms. Priming moves that work into startup. |
| Qwen4 | Check the complete footprint | [Seven Qwen4 releases](hardware/README.md) need at least 14.60 GiB for the language weights alone, even after separating the lookup tables. Extra system RAM leaves the 12 GiB GPU limit in place. |

Sprint uses a quantized output projection and recomputes the top 64 scores from the original weights. Normal verification checks every proposal against **that** target. The output can still differ from a full-precision output head. The historical `--quick` mode relaxes verification and can produce plausible errors or repeated paragraphs. Read [the actual answers](rtx3060/qwen35/warm/compare.html) before comparing headline rates.

## Replay on a laptop

Open [explorer.html](explorer.html) from a local checkout. It works offline with no server. Select a comparison, search by prompt and move across the plot to read both token counts. The top figures summarize the whole comparison.

* Select **Only changed answers** in a writing comparison to [find the first difference](explorer.html#proposals/9). The explorer counts identical token IDs at the start of the two outputs when both traces contain them. It highlights the first changed character in the visible text.
* In the first study, select **Only missed edits** to see the [lines that differ from the reference](explorer.html#edits/7). Select **Next forced end** to inspect a token the drafter could not propose.

```sh
python3 -SB scripts/verify.py
```

Use Python 3.11 or newer and Bash. This command checks the evidence, regenerates tables and the explorer in temporary directories, and compares both clients against the [installed inventory](provenance/README.md). The [vocabulary replay guide](vocabulary/REPLAY.md) includes the token-ID checks. To exercise the explorer in a browser, run `python3 -B explorer/check_page.py` with Playwright and its Chromium executable installed. Set `BROWSER_BIN` to use an existing Chromium binary.

To bundle a clean Git checkout, run `python3 -SB scripts/export_kit.py ../my-inference-kit` with a new destination outside the repository. The exporter checks the full replay from the extracted commit and writes a source ZIP, the client ZIPs, the PDFs and SHA-256 checksums. The [provenance notes](provenance/README.md) describe the files copied from the serving host.

## On the GPU host

The [long-context client](context/CHAT.md) and [original client](rtx3060/qwen35/stride/CHAT.md) are version-specific research tools for Linux, vLLM 0.36.0, the measured [4B checkpoint](rtx3060/qwen35/warm/models.json) and a systemd user session. The following commands assume a prepared installation. Use two terminals. Only start a server if the GPU is free.

```sh
cd ~/qwen35/long
bash chat9.sh demo
```

```sh
cd ~/qwen35/long
python3 -SB status9.py demo --wait --memory
python3 -SB ask9.py demo --chat --gaps
```

Enter one question per line. Type `:reset` to start over or press Ctrl-D to leave the client. For independent one-shot commands, stay in this directory.

```sh
printf '%s\n' 'Explain why clouds look flat underneath.' | python3 -SB ask9.py demo --gaps
printf '%s\n' 'def size(n=8):' '    return n' | python3 -SB ask9.py demo --edit 'Change the default to 12.' --gaps
```

Stop the server with `bash stop.sh demo` in the same directory. To prepare another host, export the base client with `python3 -SB scripts/export_chat.py /path/to/qwen35.zip` and the extension with `python3 -SB scripts/export_long.py /path/to/long.zip`. Extract the extension under `qwen35/` after preparing the base. The [installation notes](rtx3060/qwen35/warm/REPLAY.md) cover the dependencies and model staging on the GPU host. The ZIP excludes the runtime, private endpoint files and model. The [launcher](rtx3060/qwen35/warm/install/serve.sh) binds to loopback.

For independent requests without turn history, use `python3 -SB ask9.py demo --interactive`. The original Stride client was also used to compare command overhead. For separate shell commands, the [optional Go client](client/README.md) cut the median wait for first text from **73.9 to 35.5 ms**. All 60 short pairs returned identical replies on the same server. Both clients spent about 26 ms in prefill.

[![Median wait from a fresh command or an open client to visible text on 28 longer messages](client/latency.svg)](client/README.md)

On the [28 longer messages](client/open_cases.csv), keeping Python open got the first text in **33.4 ms** at the median. This was as quick as the open Go client. For the same 495-token cheese essay, moving from a fresh Python command to a fresh Go command saved 52 ms over the whole response.

## Study index

| Question | Evidence |
|---|---|
| When does a follow-up skip a long file? | [Time by context length](context/windows.csv) · [Matched requests](context/paired.csv) · [GPU telemetry](context/telemetry.csv) |
| What does Sprint's output layer change? | [Original and approximate scores](projection/README.md#results) · [Same prompt and seed](explorer.html#heads/3) · [Scores compared directly](projection/diagnostics.csv) |
| Can we propose unchanged code directly from the input? | [Source lookup](lookup/README.md) · [24 new edits](lookup/tasks.json) · [Time by component](lookup/factors.csv) |
| Does greedy verification always give the same text? | [Original output head](lookup/ORIGINAL.md) · [Inspect two replies](explorer.html#single/2/183) · [Every change and repeat](lookup/head_stability.csv) |
| Should chat proposals be cooler? | [Keep the default](sampling/README.md#results) · [48 pairs of answers](explorer.html#proposals/1) · [30 short challenges at two seeds](sampling/paired.csv) |
| Is a smaller draft vocabulary faster for writing? | [DFlash rose from 144 to 172 tok/s](dflash/README.md#results) · [Two more replies hit the length limit](explorer.html#parallel/40) |
| Can the draft use the identifiers in the input? | [Vocabulary and block endings](vocabulary/README.md) · [Fresh prompts](vocabulary/fresh.json) |
| Does a longer proposal help a neural draft? | [Six versus eight](vocabulary/LENGTHS.md) · [Try it](vocabulary/TERMINAL.md) |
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
