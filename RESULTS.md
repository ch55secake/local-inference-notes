# Results and methods

[Project home](README.md) · [Interactive explorer](index.html) · [Papers](paper/README.md) · [Reproduce the measurements](#replay-on-a-laptop)

**How fast can one 12 GiB RTX 3060 answer a single request?** We measure Qwen3.5 through vLLM, from command launch to the last token, and check what happens to the output.

| Workload on a warm 4B model | Tokens/s overall | Median first text | What came back |
|---|---:|---:|---|
| [Everyday messages](rtx3060/qwen35/stride/README.md#ordinary-chat) | **203** | 34 ms | All 30 replies stopped naturally |
| [Returning a function with a small edit](lookup/WIDE.md#all-64-functions) | **553** | 114 ms | 50 of 64 functions matched the requested change exactly |

Each row measures one stream, including the initial wait. Chat uses the HTTP service and Sprint's approximate output scores. The editor runs in process with the checkpoint's original output layer. It can reuse unchanged code from the prompt. Neither rate includes model loading.

**Start here** &nbsp; [Compare changes to 32K–65K files](midrange/explorer.html) · [Compare first reads and follow-ups](context/explorer.html) · [Read the cheese essay with all four client timings](explorer.html#command/25) · [Watch a function change one token at a time](explorer.html#copy/1/118) · [Choose a setting](#what-to-use)

The archive includes code, timing traces, model replies and the papers. Open `explorer.html` locally to use the interactive comparisons offline. No model weights are included.

**Papers** &nbsp; [Draft vocabulary](pdf/01-prompt-vocabulary.pdf) · [Command latency](pdf/02-command-latency.pdf) · [Copying code](pdf/03-source-proposals.pdf) · [Scoring costs](pdf/04-scoring-costs.pdf) · [Long context](pdf/05-long-context.pdf) · [Changing files](pdf/06-changing-files.pdf) · [Python completions](pdf/07-python-completions.pdf) · [Project layout](pdf/08-project-layout.pdf) · [Chat checkpoints](pdf/09-chat-checkpoints.pdf)

**Tools** &nbsp; [Explore the traces](explorer.html) · [Replay](#replay-on-a-laptop) · [Use the client](#on-the-gpu-host) · [Check model fit](hardware/README.md)

## Can the first file load while you type?

**Yes.** A fresh 65K log took **33.10 seconds after Enter** on a loaded 4B model. With [Focus Ready](midrange/PRELOAD.md) and 38 seconds of simulated typing, the reply began **90 ms after Enter**. The GPU spent 33.28 seconds reading the file during that pause. The real question reused 65,472 of its 65,535 input tokens. Both commands returned the correct ticket and answered a follow-up correctly.

This hides some or all of an expensive first read. It requires an extra local request that generates one discarded token. On a 49K log with 10 seconds to type, the wait fell from 22.54 to 12.87 seconds. Each time comes from one command. [Compare every delay](midrange/typing_pairs.csv) · [Read the timing protocol](midrange/PROTOCOL.md#start-a-chat-before-the-question-is-ready)

**Check code answers.** All 36 ticket lookups in the timing test were correct. In a [Python test](midrange/README.md#switching-between-code-questions-and-edits), the same question about `def book(name, folder)` returned `folder` on a fresh read and `parts` after reuse. The fast response in that case was wrong.

**Repeating function signatures helped one kind of question.** In [Note 8](pdf/08-project-layout.pdf), putting a Python function list after the full source raised correct parameter names from **48 to 63 out of 72**. It cost 2.42 seconds across the three sessions. On questions about calls inside those functions, the same list took the score from just 3 to 4 out of 70. [Try the file tool](midrange/ORDER.md) · [Check each answer](midrange/declaration_pairs.csv)

## What happens when the file changes?

**Put files you expect to edit last.** We [moved three files](midrange/ORDER.md) once before the session, keeping the entire project. Across 32K, 49K and 65K inputs, the nine planned edit checks took **24.76 seconds**, down from 138.14. Every changed value was correct. [Packing the largest attachment](midrange/pack_times.csv) took a median of 35 ms. Counting the opens, six other edits, unchanged questions and undos, the 45 commands took 215.97 seconds instead of 341.48. Two answers to the same question became wrong. In a [separate run](midrange/joined_summary.csv), adding a signature list to this layout left the total time almost unchanged and introduced two more errors. [See the error and the timings](midrange/README.md#moving-three-files-before-the-first-question).

On a **65,536-token log**, one late edit made the original service recompute the entire prompt. [Focus](midrange/CHAT.md) reused 62,208 tokens. The answer started after **2.28 seconds**, down from 35.28. The first read still took 33.55 seconds. All three profiles below use normal verification and keep the attention cache in BF16.

| First input | Focus first read | Focus follow-up | Original late edit | One setting | Focus late edit | Focus writing |
|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | 13.78 s | 67 ms | 14.05 s | 2.39 s | **1.44 s** | 163 tok/s |
| 49,152 | 22.91 s | 85 ms | 23.75 s | 3.01 s | **1.83 s** | 140 tok/s |
| 65,536 | 33.55 s | 95 ms | 35.28 s | 3.69 s | **2.28 s** | 141 tok/s |

The middle edit column shows the effect of `--prefix-cache-retention-interval None` on vLLM 0.36.0. It preserved all 30 responses in this test. Focus also changes where recurrent states are saved and how attention runs. All 21 graded answers still passed. Of the nine sampled writing replies, 8 changed. First text is timed with the server loaded. A follow-up is the median of two new questions about the unchanged file. Writing rates cover one stream, excluding the wait and the first group of tokens. A change near the start can still cost a full read.

**In the terminal**, an independent [five-question exercise](midrange/README.md#in-the-terminal) on Focus took 33.17 seconds to the first token on a fresh 65K file, 120 ms for a chat follow-up, 2.26 seconds after a late edit and 92 ms after undo. Both clients retrieved the expected ticket on all three file sizes. [Try it](midrange/CHAT.md#try-a-long-file)

**On Python projects** we asked for a default value, edited it and restored it at three positions across three snapshots. All 27 replies matched the originals and were correct. Total time fell from **298.68 to 186.94 seconds**, including first reads. In the 53-file project, a late edit took 2.90 seconds to first text, a middle edit 19.47 and an early edit 32.85. [Inspect all nine requests per project](midrange/source.csv).

**When copying shared pages**, vLLM described one operation with [82,976 runs of contiguous bytes](midrange/PAGE_COPY.md). Reading each page in memory order needed 68 runs. Two 65K follow-ups dropped from 163 and 165 ms to 99 and 98 ms. All 30 responses in the comparison matched the previous BF16 run.

**On repeated questions**, reusing token IDs on the CPU brought first text forward in all 48 pairs on each of two servers. With short-query GPU splitting enabled, the median saving from the CPU change was 99 ms in the 65K band. All answers and GPU hit lengths matched. [Separate the two changes](midrange/README.md#what-changed-for-a-real-request).

**When a chat continues**, keeping Qwen’s empty answer header cut median wait for the [next ticket lookup](midrange/explorer.html#chat) from **632 to 180 ms**. Both methods got 24 of 24 right. Including the preceding writing, the two interleaved chats took **274 versus 355 seconds**. Three more complete file reloads outweighed the savings. In [two continuous 49K chats](midrange/README.md#what-happens-in-one-continuous-chat), waits for ticket replies fell from 490 to 222.5 ms without reloads. Seven of eight writing replies changed. The [experimental client](midrange/HISTORY.md) leaves this change off by default.

**Where the file ends matters.** On the same questions with the faster page copy enabled, [saving a matching checkpoint in both caches](midrange/README.md#what-if-the-shared-file-ends-inside-a-page) cut 48 follow-ups from **11.17 to 7.03 seconds**. The 49K file benefited most. The 65K file already had a suitable checkpoint. Every answer stayed identical and correct.

When editing code with a large file attached, putting the file and the instruction in [two user messages](midrange/README.md#attaching-a-python-project-to-an-edit) added four tokens. Across 24 additional Python functions at two sizes, exact code matches rose from **9 to 31 out of 48** after removing one enclosing Markdown fence. The optional `--bare-function` filter cannot judge whether a change is right.

**For small Python edits**, [Focus Edit](midrange/SOURCE-EDITS.md) can draft from the original function and switch back to neural drafting when progress stalls. It cut 36 warm terminal commands from **52.80 to 39.79 seconds**. The replies matched on every pair. Only **22 of 36** matched the requested change. Median first text stayed near 264 ms. Loading the three files took another 69 seconds per method. The timings exclude deliberate pauses between commands. In four [separate sessions](midrange/explorer.html#edit-sessions) including file reads and pauses, the same change saved **12.6%** across two run orders. [Compare the pairs](midrange/explorer.html#drafts) · [Read the caveats](midrange/README.md#does-that-carry-over-to-new-edits-in-the-terminal)

**With [Focus Fast](midrange/FAST.md) and `--source-drafts --drafts 13`**, those same 36 warm edits took **37.25 instead of 53.57 seconds** against neural drafts on the same worker. All 22 exact matches stayed exact. One incorrect answer changed. Across the 27 pairs with identical output, length and cache reuse, time fell from 39.31 to 26.97 seconds. Including file reads the saving was 13.5%. The main gain came after the first text appeared. For the more conservative option, use `--source-drafts` alone. Seven proposals preserved all 36 replies here and saved 25.6% of warm command time. [Compare the terminal runs](midrange/README.md#how-fast-is-the-two-file-editor-in-a-terminal)

**At 65K we eliminated 14 reloads** by keeping the pages leading to two attached files near the end of the eviction queue. The 24 warm source edits fell from 223.81 to **28.89 seconds** with the same memory allocation and identical replies. On the improved worker neural drafting took 41.67 seconds. All 24 pairs matched at 65K, including eight incorrect edits. Across the three input sizes the wider method took **79.10 versus 118.90 seconds** and changed three replies. Both paths matched 48 of 72 requested edits. [Inspect the cache hits](midrange/README.md#keeping-both-paths-while-checking-thirteen-proposals) · [Use Focus Fast](midrange/FAST.md)

**Where the reply starts matters.** On 24 more functions at three sizes, the [ordinary editor](midrange/explorer.html#function-start) returned **29 exact edits out of 72**. Supplying `def name` gave **43**. Supplying one more character, `def name(`, gave **zero**. [Inspect the first token](midrange/explorer.html#one-token) or [read Note 7](pdf/07-python-completions.pdf). All 29 remaining misses in the name-only run passed the syntax check. Review the code. On one server, [reusing unchanged text on the CPU](midrange/explorer.html#name-cache) cut those 72 named commands from 68.01 to 61.65 seconds. All replies stayed identical.

**Try it** &nbsp; [Open the offline explorer](midrange/explorer.html) · [Read the paper](pdf/06-changing-files.pdf) · [See the Python tests and limitations](midrange/README.md) · [Reload a file from chat](midrange/CHAT.md)

### How fast is new writing?

On [36 additional engineering prompts](midrange/writing_rates.csv), Focus streamed **151.1 tokens/s** across the three sizes, up from 129.5 on the original 131K service. The complete replies took **89.30 seconds**, down from 111.51. With the optional 8-bit cache they took **81.59 seconds** at 162.3 tokens/s. BF16 produced 13,094 tokens and INT8 produced 12,774. First reads are excluded. These are new prompts, including both greedy and sampled decoding. We graded the separate ticket questions and Python edits. The open-ended writing was timed only.

### Switching between large files

**Try [Last Step](midrange/LASTSTEP.md) for two large attachments.** The old worker refreshed the priority of cached files only when it still had at least 1,024 prompt tokens to process. Extending this through the last part of the prompt prevented all six full reloads in two 65K comparisons. The GPU still used **11,251 MiB at peak**.

| Time for 14 return commands | Original 88% | Larger cache, 90% | Final refresh, 88% |
|---|---:|---:|---:|
| 65K project in two separate sessions | 111.99 s | 14.47 s | **14.56 s** |
| Different file orders and tasks | 106.51 s | 9.07 s | **9.12 s** |

Opening the two files still took about 66 seconds combined in each case. With the original layouts the 16 commands including both opens took **80.80 seconds**, down from 178.36. The largest first-text delay on return fell from 32.84 seconds to 387 ms. The [larger cache](midrange/POOL90.md) used another 244 MiB, leaving 428 MiB free. At 32K and 49K both files already fit in every configuration. Across the full 48-command test the [GPU board energy](midrange/session_power.csv) fell from 12.63 to 8.01 Wh, including pauses between commands.

All 64 replies matched across the three settings, including errors. Only 6 of 16 commands at 65K in the first comparison and 9 of 16 in the second matched their references. Check the [timings and answers](midrange/README.md#keeping-both-files-without-a-larger-cache) before relying on a fast response.

**We first tested [the 90% client](midrange/PRIOR90.md) on two ongoing chats.** On the last switch, two tokens made a cached state unusable. Selecting an earlier checkpoint reduced the delay on the same 70,008-token input from **36.49 seconds to 801 ms**. Across 32 returns this worker took 85.64 seconds, with a 175 ms median wait for text. It changed one writing reply and got all 18 ticket checks right. Both workers peaked at 11,495 MiB. [Read Note 9](pdf/09-chat-checkpoints.pdf) · [Inspect the switch](midrange/marker_pairs.csv)

**What about the next switch?** We repeated the 34 turns and added six more ticket questions after each chat exceeded 70K. The first two switches cost about 37 seconds each. A [two-head attention buffer](midrange/README.md#how-much-space-does-attention-actually-need) let us increase vLLM’s memory fraction from 0.90 to 0.91. All 40 input digests and replies matched, and all 24 ticket answers were correct. The [last six replies](midrange/README.md#six-more-switches) took **1.10 seconds instead of 74.97**. Total client time including first reads fell from 226.88 to 153.79 seconds. Peak GPU use rose by 6 MiB. Both tests used the same two synthetic logs.

**What if the prompts are identical?** [Replaying the same conversation](midrange/README.md#same-prompts-different-cache-rules) on three 90% workers reproduced both stalls. Extending the priority interval and favoring recent questions cut 32 complete replies from **165.24 to 85.97 seconds**. The sum of waits for text fell from 90.44 to 10.87 seconds. After streaming began all three workers needed about 75 seconds. All 18 tickets stayed correct. Ten of 16 ungraded writing replies changed under the combined rule.

**How much did memory matter?** With two growing chats the final refresh alone still had six full reloads. At 90% the original priority rule stopped at 68,608 input tokens. Extending the rule to 73,728 eliminated the two remaining reloads in that run. Across [32 returns](midrange/README.md#two-chats-without-a-reset), client time fell from 165.29 to **99.19 seconds**. All 18 ticket checks passed in both runs. Three of 16 writing replies changed. The first read of each file still took about 33 seconds.

Two 65K logs and one 32K log together exceeded the BF16 cache in Focus. The optional **Focus8** variant stores keys and values in INT8. It leaves the weights and 131,072-token request limit unchanged. In an [eight-request rotation](midrange/rotation.csv), Focus8 started each of the five return visits in **76 to 113 ms**. Focus had to read two of the files again. Total time fell from **128.87 to 81.87 seconds**. Both runs answered all eight questions correctly. On the 27 Python lookups, the two totals were 186.94 and 188.86 seconds. BF16 is the default. On the [72 code edits](midrange/practice.csv), BF16 matched the expected code 48 times and INT8 matched 46 times. The same 24 functions were repeated at three input sizes.

A [second BF16 configuration](midrange/README.md#keeping-three-files-in-bf16) also kept all three logs available. It took 82.20 seconds overall with 0.73 seconds for all five returns. The smaller draft reservation precludes the six proposals used for edits in Focus and the configuration left only 354 MiB free during this test.

**Does the eviction rule itself help?** On one BF16 server we gave priority to either one or two previous files. Across [two new sequences](midrange/switch_summary.csv) with three files apiece, the server reused a prefix on 4 of 12 returns with one path and all 12 with two. The 18 requests took **382.11 and 163.87 seconds** in total. All 18 replies matched and were correct. Both policies averaged 161 W on the GPU board. The shorter runs cut [estimated board energy](midrange/README.md#did-it-also-save-energy) from 17.12 to 7.39 Wh including the gaps between visits within each sequence. This result depends on switching back to the same files. The first reads cost about the same.

**Should I enable file priority?** Check the reused token count after switching. With [two 65K files in separate terminals](midrange/explorer.html#two-files), `--keep-file` prevented ten complete reloads across two trials. We changed both files and reversed the order of the settings for the second trial. The 68 requests took **662 versus 338 seconds** including the initial reads. Each setting got 36/36 tickets right. Ten of 32 writing replies changed. With a 49K and a 65K log the ordinary setting already avoided reloads. Across two such comparisons all 86 answers matched, and client time hardly changed. [Which pages disappeared?](midrange/README.md#what-happened-in-two-terminals)

**What if each file changes?** We edited a timeout near the end of each of three Python archives, then undid the edits. Saving [earlier checkpoints](midrange/README.md#why-remembering-two-file-ends-can-still-fail) brought the six return visits from **139.54 to 11.32 seconds**. All three configurations retrieved the correct value on all nine visits. This trial uses a research worker with four draft positions. [Compare the requests](midrange/projects.csv) · [Include cooling pauses](midrange/elapsed.csv)

**In the [Projects client](midrange/PROJECTS.md)** we opened, edited and restored three synthetic logs. Saving earlier checkpoints cut six return visits from **141.02 to 11.13 seconds**. All nine answers matched the tickets with both settings. The first reads took about 71 seconds either way. Estimated GPU energy over the exercise fell from 9.70 to 3.60 Wh. This experimental client left just **354 MiB free** and needs an otherwise free GPU. [Visit timings](midrange/explorer.html#project-client) · [Test conditions](midrange/README.md#three-changing-files-in-a-terminal)

For edits at [different positions](midrange/README.md#what-if-the-edit-location-varies), `--checkpoints spread` reused a prefix on six of nine edits, compared with two for `tail`. The nine edits took 140 and 174 seconds. The full 27-visit comparison saved 9% in request time. All replies matched. [Explore where each edit fell](midrange/explorer.html#spread)

## How long until the next answer?

The [original long-context service](context/CHAT.md) expands the window from 4,096 to **131,072 tokens** on one 12 GiB card. It keeps the attention cache in BF16. The optional 262,144-token service uses an 8-bit cache. Both keep the model on the GPU.

| First input | First text | Different question on the same file | Writing after the read |
|---:|---:|---:|---:|
| 8,192 tokens | 2.91 s | 128 ms | 170 tok/s |
| 32,768 tokens | 14.22 s | 187 ms | 129 tok/s |
| 130,048 tokens | 98.36 s | 401 ms | 69 tok/s |
| 260,096 tokens, optional INT8 | 314.61 s | 833 ms | 37 tok/s |

The last row uses [a different cache precision](context/README.md#the-optional-larger-window) and a shorter writing cap. The two follow-ups per file ask about different release tickets. Writing speed measures a separate streamed answer after the first chunk. On 30 short messages that BF16 service averaged **206 tok/s overall**. It wrote more than the old service and took slightly longer in total.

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
| Two growing chats | [Return 91](midrange/RETURN91.md) and `--keep-file` | Both histories grew past 70K. All 40 replies matched the previous 90% setup with two fewer reloads. |
| Reproduce the 34-turn test | [Before the chat marker](midrange/PRIOR90.md) with `--chat --context FILE --keep-file --gaps` | [All 32 returns started within 801 ms](midrange/README.md#two-chats-without-a-reset) on the test logs. Requires a dedicated GPU. |
| Return to two 65K projects | [Last Step](midrange/LASTSTEP.md) and `--keep-file` | [14 returns in 14.56 seconds](midrange/laststep_summary.csv) on the two-copy project. Both initial reads still cost about 66 seconds combined. |
| Everyday messages | Sprint 4B, normal verification, four drafts | [202.7 tok/s including the wait](rtx3060/qwen35/stride/README.md#ordinary-chat) over 30 naturally stopped replies. Median first text was 33.8 ms. |
| Edit an existing function | [Standalone editor](lookup/EDITOR.md), weighted lookup at 15 | [552.6 tok/s overall](lookup/wide_aggregate.csv) on the 64 functions. Review the diff before applying. The GPU must be free to launch this separate tool. |
| Chat and edit in one terminal | [Foreground terminal](vocabulary/TERMINAL.md), `--interactive --copy native` | [481 tok/s overall](lookup/README.md) on 24 Python edits. Use `:edit` and a specific instruction. |
| Edit through the installed HTTP client | Greedy, instruction last, six drafts with `--edit` | [24/24 faster](vocabulary/README.md#independent-http-control) than four on a warm repeat. Every reply stayed identical. 18/24 edits were exact. |
| Edit a function with a large archive attached | Experimental [Focus Edit](midrange/SOURCE-EDITS.md) with `--source-drafts` | [31 of 36 warm commands finished sooner](midrange/terminal_edits.csv). Both modes matched the same 22 edits. |
| Alternate between two long file chats | [Focus Pair](midrange/TWO-CHATS.md) with `--keep-file` | [Ten reloads fell to zero](midrange/README.md#what-happened-in-two-terminals) across two trials with two 65K logs in separate terminals. No benefit on our mixed 49K and 65K workload. Writing could change. |
| Revisit three logs after late edits | [Projects](midrange/PROJECTS.md), `--checkpoints tail` | Six returns took [11.13 s](midrange/terminal_project_summary.csv) on an otherwise idle GPU. The client left 354 MiB free. |
| Attaching a file before typing | [Focus Ready](midrange/PRELOAD.md) with `--context FILE --chat --keep-file --preload --gaps` | The read starts when the chat opens. An immediate question skips the extra request. |
| Work on a changing file | [Focus](midrange/CHAT.md) with `--context FILE --chat --gaps`. Type `:reload` after saving. | Across three Python snapshots the first text after a late edit arrived in [1.54 to 2.90 s](midrange/source.csv). Reloading a changed file clears earlier turns. |
| Chat about a file | [Long context](context/CHAT.md), `--context FILE --chat --gaps` | The first read of 18 Python files took 11.07 s. Eight independent follow-ups with the same file took a median 163 ms to first text. |
| A longer input | Time prefill separately | [1,024 input tokens](rtx3060/qwen35/stride/README.md#time-to-first-text) took 330 ms of prefill and 340 ms to first text. Four thousand took 1.31 s and 1.32 s. |
| First request after startup | Wait for all readiness probes | [The first normal request](rtx3060/qwen35/warm/README.md#where-the-33-seconds-went) once waited 14.28 seconds. The repeat waited 34 ms. Priming moves that work into startup. |
| Qwen4 | Check the complete footprint | [Seven Qwen4 releases](hardware/README.md) need at least 14.60 GiB for the language weights alone, even after separating the lookup tables. Extra system RAM leaves the 12 GiB GPU limit in place. |

Sprint uses a quantized output projection and recomputes the top 64 scores from the original weights. Normal verification checks every proposal against **that** target. The output can still differ from a full-precision output head. The historical `--quick` mode relaxes verification and can produce plausible errors or repeated paragraphs. Read [the actual answers](rtx3060/qwen35/warm/compare.html) before comparing headline rates.

## Replay on a laptop

Start with [index.html](index.html) for the long-file results. Open [explorer.html](explorer.html) for individual short prompts and edits. It works offline with no server. Select a comparison, search by prompt and move across the plot to read both token counts. The top figures summarize the whole comparison.

* Select **Only changed answers** in a writing comparison to [find the first difference](explorer.html#proposals/9). The explorer counts identical token IDs at the start of the two outputs when both traces contain them. It highlights the first changed character in the visible text.
* In the first study, select **Only missed edits** to see the [lines that differ from the reference](explorer.html#edits/7). Select **Next forced end** to inspect a token the drafter could not propose.

```sh
python3 -SB scripts/verify.py
```

Use Python 3.11 or newer and Bash. This command checks the evidence, regenerates tables and the explorer in temporary directories, and compares both clients against the [installed inventory](provenance/README.md). The [vocabulary replay guide](vocabulary/REPLAY.md) includes the token-ID checks. To exercise the explorer in a browser, run `python3 -B explorer/check_page.py` with Playwright and its Chromium executable installed. Set `BROWSER_BIN` to use an existing Chromium binary.

To bundle a clean Git checkout, run `python3 -SB scripts/export_kit.py ../my-inference-kit` with a new destination outside the repository. The exporter checks the full replay from the extracted commit and writes a source ZIP, the client ZIPs, the PDFs and SHA-256 checksums. Open `index.html` in the export to select a file size, inspect the five terminal requests and compare warm work with whole sessions. Both the file and long-context explorers work offline. The [provenance notes](provenance/README.md) describe the files copied from the serving host.

## On the GPU host

The [Focus client](midrange/CHAT.md), [long-context client](context/CHAT.md) and [original client](rtx3060/qwen35/stride/CHAT.md) are version-specific research tools for Linux, vLLM 0.36.0, the measured [4B checkpoint](rtx3060/qwen35/warm/models.json) and a systemd user session. The following commands assume a prepared installation. Use two terminals. Only start a server if the GPU is free.

```sh
cd ~/qwen35/focus
python3 -SB temperatures.py --serve demo
```

```sh
cd ~/qwen35/focus
python3 -SB status9.py demo --wait --memory
python3 -SB ask9.py demo --chat --gaps
```

The first command [monitors CPU, GPU and NVMe temperatures](midrange/CHAT.md#start-the-server) on Rake and stops its own server at the experimental cutoffs. It needs Linux k10temp, NVMe and NVIDIA sensor readings. Running the underlying launcher `bash chat9.sh demo` directly omits these checks.

Enter one question per line. Add `--context FILE` to load a local document. Type `:reload` to reread it after an edit, `:reset` to start a fresh conversation or Ctrl-D to leave the client. For independent one-shot commands, stay in this directory.

```sh
printf '%s\n' 'Explain why clouds look flat underneath.' | python3 -SB ask9.py demo --gaps
printf '%s\n' 'def size(n=8):' '    return n' | python3 -SB ask9.py demo --edit 'Change the default to 12.' --gaps
```

Stop the server with `bash stop.sh demo` in the same directory. To prepare another host, export the base client with `python3 -SB scripts/export_chat.py /path/to/qwen35.zip` and the Focus extension with `python3 -SB scripts/export_long.py /path/to/focus.zip --focus`. Omit `--focus` for the earlier long-context client. Extract the extension under `qwen35/` after preparing the base. The [installation notes](rtx3060/qwen35/warm/REPLAY.md) cover the dependencies and model staging on the GPU host. The ZIP excludes the runtime, private endpoint files and model. The [launcher](rtx3060/qwen35/warm/install/serve.sh) binds to loopback.

For independent requests without turn history, use `python3 -SB ask9.py demo --interactive`. The original Stride client was also used to compare command overhead. For separate shell commands, the [optional Go client](client/README.md) cut the median wait for first text from **73.9 to 35.5 ms**. All 60 short pairs returned identical replies on the same server. Both clients spent about 26 ms in prefill.

[![Median wait from a fresh command or an open client to visible text on 28 longer messages](client/latency.svg)](client/README.md)

On the [28 longer messages](client/open_cases.csv), keeping Python open got the first text in **33.4 ms** at the median. This was as quick as the open Go client. For the same 495-token cheese essay, moving from a fresh Python command to a fresh Go command saved 52 ms over the whole response.

For the optional 8-bit variant, export with `python3 -SB scripts/export_long.py /path/to/focus8.zip --focus8` and use `~/qwen35/focus8` in both terminals. Run only one server on the GPU at a time.

For two large attachments, run `python3 -SB scripts/export_long.py /path/to/focus-pair.zip --focus-pair`. Use the [Focus Pair guide](midrange/TWO-CHATS.md) and pass `--keep-file` to both clients on the same private worker.

For [two growing chats](midrange/RETURN91.md), use `python3 -SB scripts/export_long.py /path/to/return91.zip --return91` and extract it on the GPU host under `~/qwen35`. Work in `~/qwen35/return91`. This is the two-head, 91% version that matched all 40 replies. The [optional early write](midrange/TURN91.md) is available through `--turn91`. It changed one writing reply. See the [comparison](midrange/README.md#six-more-switches) before switching.

For [the earlier 90% chat test](midrange/PRIOR90.md), run `python3 -SB scripts/export_long.py /path/to/prior90.zip --prior90`. Use `~/qwen35/prior90` on the GPU host. The client targets Qwen’s empty thinking marker and needs 90% of the GPU memory budget for vLLM.

For the [final prefill refresh](midrange/LASTSTEP.md), run `python3 -SB scripts/export_long.py /path/to/laststep.zip --laststep`. Use `~/qwen35/laststep` in both terminals. This version supports `--preload`, `--keep-file` and verified source proposals in the same client.

To reproduce the memory comparison on a dedicated 12 GiB card, build `python3 -SB scripts/export_long.py /path/to/pool90.zip --pool90`. The [launch guide](midrange/POOL90.md) covers chat, preloading and verified drafts. The model, code and stored precision match Focus Ready. The launcher gives vLLM 90% of device memory.

For [reading while you type](midrange/PRELOAD.md), build `python3 -SB scripts/export_long.py /path/to/focus-ready.zip --focus-ready`. This client has the same server as Focus Fast and adds the opt-in `--preload` switch. Its included Python sample can be opened with `python3 -SB ask9.py demo --chat --keep-file --preload --gaps --context samples/project-65536.txt` in the extracted directory after starting the server.

For the two-path BF16 editor, build `python3 -SB scripts/export_long.py /path/to/focus-fast.zip --focus-fast`. [Focus Fast](midrange/FAST.md) can verify seven proposals with a neural hint or thirteen from the prompt.

For the original Python editor, use `python3 -SB scripts/export_long.py /path/to/focus-edit.zip --focus-edit`. Extract under `qwen35/` and try [the included example](midrange/SOURCE-EDITS.md) on a fresh server. Source drafting requires `--source-drafts` on the edit command. Ordinary questions use neural drafting.

To try [starting the reply with the original function name](midrange/START-NAME.md), run `python3 -SB scripts/export_long.py /path/to/focus-name.zip --focus-name`. Use `ask_name.py` with `--source-drafts --begin-function` in the new directory. This changes the prompt. It only makes sense for an edit that preserves the function name.

For three changing files, export the experimental BF16 client with `python3 -SB scripts/export_long.py /path/to/projects.zip --projects` and follow the [Projects exercise](midrange/PROJECTS.md). Run it in a separate directory from Focus. The default `tail` setting targets changes near the end. `ends` serves as a control and `spread` tries to space the additional checkpoints across the file.

To test protecting checkpoints as the file is read, build `python3 -SB scripts/export_long.py /path/to/projects-during.zip --projects-during`. Follow the same procedure in `~/qwen35/projects-during` and run `python3 -SB try_projects.py demo --checkpoints during`.

## Study index

| Question | Evidence |
|---|---|
| Can an edit skip unchanged code? | [First reads and edits](midrange/main.csv) · [Python defaults](midrange/source.csv) · [File switching](midrange/rotation.csv) · [All requests](midrange/requests.csv) |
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
