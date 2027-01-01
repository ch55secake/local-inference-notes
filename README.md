# Local Inference Notes

How fast can one **12 GiB RTX 3060** answer, edit code and return to a large file? We timed **Qwen3.5-4B AWQ** on **vLLM 0.36.0**, one request at a time.

| Workload | Result | Measurement |
|---|---:|---|
| [Everyday chat](rtx3060/qwen35/stride/README.md#ordinary-chat) | **203 tok/s** | 30 warm replies. Median time to first text was 34 ms. |
| [Function edits](lookup/WIDE.md#all-64-functions) | **553 tok/s** | The in-process editor matched 50 of 64 target functions. |
| [32K–65K writing](midrange/tables/overview/writing_rates.csv) | **151 tok/s** | Rate after first text across 36 engineering prompts. |
| [65K late edit](midrange/tables/overview/main.csv) | **35.28 s → 2.28 s** | First text after a ticket change. 62,208 tokens reused. |
| [65K preload](midrange/tables/overview/typing_pairs.csv) | **33.10 s → 90 ms** | Wait after Enter with 38 s of simulated typing. |

**These are five separate measurements.** [Stride](rtx3060/qwen35/stride/README.md) ran chat, the [standalone editor](lookup/EDITOR.md) copied code, [Focus](midrange/CHAT.md) handled writing and the late edit, and [Focus Ready](midrange/PRELOAD.md) handled preloading. Use [Last Step](#on-the-gpu-host) for a single client covering all five tasks.

Chat and edit rates include the initial wait on a loaded model. The editor uses the checkpoint’s original output layer. A fresh 65K file still takes about **33 seconds** to read. Preloading moved 33.28 seconds of that work into the time spent typing.

[Run the client](#on-the-gpu-host) · [Serving findings](FINDINGS.md) · [Nine papers](#papers) · [Replay the evidence](#reproduce-the-results) · [Detailed results](RESULTS.md) · [32K–65K tables](midrange/tables/README.md)

## What to try

**Keep the client open.** Starting Python for every message added more latency than the model needed for a short prompt. On 28 longer messages, median time to first text fell from 75.7 to 33.4 ms with an open client. An open Go client performed similarly. [Command timings](client/open_cases.csv)

**Keep stable text at the beginning.** A change near the start can invalidate the rest of a long prefix. We kept a whole Python project in the prompt and placed three files expected to change at the end. Nine planned edit checks took 24.76 seconds, down from 138.14. Two other answers became wrong. Use the [file order tool](midrange/ORDER.md) when you know which files will change, and check answers against the source.

**Measure the next request too.** On two copies of a 65K project, changing when the worker refreshed cache priority cut the next 14 commands from **111.99 to 14.56 seconds**. The two initial reads still took about 66 seconds together. All replies matched between settings, including mistakes. [Two file orders and the controls](midrange/README.md#keeping-both-files-without-a-larger-cache)

## General vLLM / Serving Findings

Four implementation details are worth checking on other serving stacks. The measurements below come from the RTX 3060. We have no H100 or B200 timings.

| Where to look | Observation | Evidence |
|---|---|---|
| Shared-page copy | Planning copies in memory order cut **82,976 runs to 68**. One 65K follow-up fell from 165 ms to 98 ms with identical text. | [Reproduce](FINDINGS.md#1-copy-dense-pages-in-memory-order) · [vLLM review](https://github.com/vllm-project/vllm/pull/73850#issuecomment-8292215270) |
| Chat template | The next turn stripped a four-token marker. The selected checkpoint was **two tokens past** the shared prefix. Promoting an earlier state cut the wait from 36.49 s to 801 ms. The writing changed. | [Turn 33](FINDINGS.md#2-save-a-state-the-next-turn-can-use) |
| Recurrent-state eviction | Earlier states can age out of the LRU queue on an active file. Refreshing priority restored 54,144 tokens of reuse and cut one wait from 34.09 s to 7.85 s. | [Twelve revisions](FINDINGS.md#3-keep-older-states-available-for-edits) |
| Restricted draft vocabulary | Replacing up to 256 of 40,960 draft rows with prompt IDs cut total edit time by **19.3%**. All 5,194 output IDs matched across 24 edits. | [Controlled comparison](FINDINGS.md#4-reserve-draft-rows-for-prompt-tokens) |

Run `python3 -SB scripts/check_findings.py` to check these comparisons against the saved traces on a CPU. [The findings guide](FINDINGS.md) includes the controls and a standalone CUDA reproduction of the page copy using synthetic tensors.

## On the GPU host

**Use [Last Step](midrange/LASTSTEP.md) by default.** This is the measured BF16 client for chat, attached files and function edits. It requests 88% of GPU memory from vLLM. Peak usage reached 11,251 MiB in the two-project test. The context limit is 131,072 tokens shared by the input, conversation history and output of one request.

The worker uses FlashAttention 2 for prompt processing and Triton for short queries. It copies dense shared pages in memory order and refreshes priority for two active files through the final part of prefill. The 68-run copy count applies to the recorded page layout. The worker can still evict either file.

### Prepare the client

Use a Linux GPU host with a systemd user session. **[Prepare a new host](midrange/VARIANTS.md#prepare-a-fresh-host)** before extracting the client. An existing installation can use its `~/qwen35` directory if it already contains `models/q35-4b`, `.venv`, `engine-cache` and `headers`. The ZIP excludes all four.

From the repository root, export to a new path. This step uses Python 3.11+ and needs no GPU.

```sh
python3 -SB scripts/export_long.py ../laststep.zip
```

Place the ZIP in `~/qwen35` on the prepared host. Extract it into a fresh directory once. If the client is already installed, go straight to the server command.

```sh
cd ~/qwen35
unzip -n laststep.zip
cd laststep
sha256sum --quiet -c SHA256SUMS
```

### Start one server

In the first terminal, leave the following command running on an otherwise free GPU. The supervisor checks the NVIDIA GPU, Linux `k10temp` CPU and NVMe sensors. It exits if the required readings are unavailable. [Host checks and launch details](midrange/LASTSTEP.md#start-a-server)

```sh
cd ~/qwen35/laststep
python3 -SB temperatures.py --serve demo
```

In a second terminal, wait for the API and warmup, then start a chat. Keep one request in flight at a time.

```sh
cd ~/qwen35/laststep
python3 -SB status9.py demo --wait --memory
python3 -SB ask9.py demo --chat --gaps
```

Press Ctrl-D to leave the chat. The server stays warm. To try a real attachment, start another chat in the same directory with the bundled sample or substitute your own UTF-8 file.

```sh
python3 -SB ask9.py demo --chat --context samples/project-65536.txt \
  --keep-file --preload --gaps
```

- `--keep-file` asks the worker to give the attachment priority. Open a second terminal chat with a different file to try switching between them.
- `--preload` lets the GPU start reading while you type. It can use an extra request and discard one generated token. If you already have a question ready, omit this option.
- `:reload` rereads the file and clears history when the contents change. `:reset` clears the conversation while keeping the attachment. `--gaps` reports pauses between pieces of visible text.

### Edit a function

For a small edit, provide the surrounding project as context and send one function on standard input. This example uses the sample attachment. The client prints a proposed replacement and leaves your files untouched.

```sh
printf '%s\n' 'def retry(timeout=8):' '    return timeout' |
  python3 -SB ask9.py demo --context samples/project-65536.txt \
    --edit 'Change the default timeout to 12.' --source-drafts --gaps
```

`--source-drafts` proposes text from the original source and falls back to neural drafting when progress slows. The tested path uses greedy editing with 16,384–67,584 prompt tokens. Seven proposals are the default. [Edit timings and limitations](midrange/FAST.md#edit-a-function)

**Stop the server** with `bash stop.sh demo` in the same directory to release the GPU.

<details>
<summary>Optional INT8 attention cache for file questions</summary>

Export with `python3 -SB scripts/export_long.py ../focus8.zip --focus8`. Extract under `~/qwen35` and use `~/qwen35/focus8` in both terminals. Run the same server and readiness commands. For file chat use `python3 -SB ask9.py demo --chat --context FILE --gaps`.

This earlier client changes cache precision and can change replies. It omits `--keep-file`, `--preload` and `--source-drafts`. The weights remain AWQ. [Precision comparisons](midrange/explorer.html#precision)

</details>

For paper replays, the [variant guide](midrange/VARIANTS.md) records every historical export flag, including the earlier no-flag build. The offline kit includes those packages so prior results can be reproduced.

## Two long chats on one GPU

We replayed 32 follow-ups to two 65K logs with identical input histories. Extending cache priority to longer prompts and keeping a checkpoint near the latest question cut total reply time from **165.24 to 85.97 seconds**.

[![Three cache policies on 32 returns. Waiting for text fell from 90.44 to 10.87 seconds. Generation after that took about 75 seconds in all three runs.](explorer/returns.svg)](midrange/tables/growing-chats/fixed_summary.csv)

The chart excludes both first reads. All 18 ticket lookups passed, including the two initial questions. Ten of 16 ungraded writing replies changed. [Inspect the prompts and replies](midrange/tables/growing-chats/fixed_commands.csv)

In a separate test both chats grew past 70K tokens. Two switches then stalled for roughly 37 seconds apiece. We halved the temporary attention buffer and increased the memory available to the cache. The last six replies took **1.10 seconds instead of 74.97**. All 40 replies matched. Peak memory rose by 6 MiB, leaving only 422 MiB free. [Paired measurements](midrange/tables/growing-chats/return91_pairs.csv) · [Paper 09](pdf/09-chat-checkpoints.pdf)

## Papers

Each title opens the PDF. The [paper index](paper/README.md) links the LaTeX sources, generated tables and build instructions.

| Paper # | Title | Finding | Pages |
|---:|---|---|---:|
| 01 | [The cost of a missing draft token in single-stream code editing](pdf/01-prompt-vocabulary.pdf) | Prompt tokens in a restricted draft vocabulary saved 19.3% on 24 edits with identical output IDs. | 6 |
| 02 | [How long until the first word? Timing a local language model from the shell](pdf/02-command-latency.pdf) | Keeping Python open cut median time to first text from 75.7 to 33.4 ms on 28 longer messages. | 4 |
| 03 | [Copying or predicting the next block in a code edit](pdf/03-source-proposals.pdf) | Searching the source cut two passes over 24 edits from 35.42 to 27.21 seconds with identical output. | 7 |
| 04 | [Two costs of vocabulary scoring in speculative decoding](pdf/04-scoring-costs.pdf) | A faster verifier raised writing throughput from 176 to 211 tok/s and changed seven replies. | 7 |
| 05 | [When can the second question skip the file?](pdf/05-long-context.pdf) | An initial 130,048-token read took 98.36 seconds to first text and follow-ups took about 401 ms. | 6 |
| 06 | [How much of a changed file must a model read again?](pdf/06-changing-files.pdf) | Refreshing older recurrent states cut 12 revisions from 70.57 to 44.39 seconds with identical answers. | 45 |
| 07 | [Where should a Python completion start?](pdf/07-python-completions.pdf) | Supplying `def name` raised exact edits from 29 to 43 of 72, while adding `(` reduced them to zero. | 7 |
| 08 | [Where should the files go in a long Python prompt?](pdf/08-project-layout.pdf) | Moving three files to the end sped up nine planned edit checks but cost two other correct answers. | 9 |
| 09 | [Which checkpoint can the next chat turn reuse?](pdf/09-chat-checkpoints.pdf) | Selecting a checkpoint inside the shared prefix cut one 36.49-second wait to 801 ms. | 11 |

## Reproduce the results

**Start offline.** Clone the repository and open [index.html](index.html) in a browser from disk. Select a prompt size or follow a single request through the cache. The [original explorer](explorer.html) shows the generated replies. The [full results](RESULTS.md) and [experiment protocols](midrange/PROTOCOL.md) explain how the comparisons were run.

With Python 3.11+ and Bash, run the following from the repository root. The checks replay saved evidence, compare generated tables and charts, validate client archives and check local links. They require no GPU or model download.

```sh
python3 -SB scripts/verify.py
```

To build a portable copy, run `python3 -SB scripts/export_kit.py ../inference-kit` from a clean Git checkout. Choose a new destination. The kit includes the source archive, nine PDFs, offline explorers, client packages and checksums. [Provenance](provenance/README.md) · [Model and code credits](rtx3060/qwen35/warm/SOURCES.md) · [Hardware and model fit](hardware/README.md)

**Check the answers.** Normal block verification uses Sprint’s [approximate output scores](projection/README.md). It can disagree with the original checkpoint. A correct cache hit can still return a wrong answer, and fast copying can reproduce a bad edit. We report exact answers separately wherever a reference exists. [Example of an incorrect cached reply](midrange/README.md#switching-between-code-questions-and-edits)

**Author** &nbsp; ch55secake &nbsp; · &nbsp; **Research assistance** &nbsp; Codex
