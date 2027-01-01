# Fast follow-ups on changing files

[Project home](../README.md) · [Interactive experiments](explorer.html) · [Variant guide](VARIANTS.md) · [Tables by topic](tables/README.md) · [Request log](tables/overview/requests.csv) · [Reproduction protocol](PROTOCOL.md)

For everyday use, [install Last Step](../README.md#on-the-gpu-host). To repeat a measurement, follow its protocol below. We tested Qwen3.5-4B AWQ on one 12 GiB RTX 3060. Most prompts contained 32,768 to 65,536 tokens. Input, history and output share the 131,072-token limit. The worker verified drafts against Sprint’s approximate scores.

## Find an experiment

| Question | Result | How to repeat it | Data |
|---|---|---|---|
| What does a late edit cost? | [First reads and edits](#what-to-expect-in-the-file-client) | [Focus](CHAT.md) | [Requests](tables/overview/main.csv) |
| Can reading start while I type? | [Time after Enter](#reading-the-file-while-you-type) | [Preload trial](PROTOCOL.md#start-a-chat-before-the-question-is-ready) | [Paired waits](tables/overview/typing_pairs.csv) |
| Why can a large cache hit still feel slow? | [Shared-page copying](#where-did-the-last-65-milliseconds-go) | [Model-free test](PAGE_COPY.md) · [Worker test](PROTOCOL.md#randomized-request-pairs) | [Within-worker pairs](tables/page-copy/within_pairs.csv) |
| Can two projects share the cache? | [Two file orders](#keeping-both-files-without-a-larger-cache) | [Last Step](PROTOCOL.md#refreshing-a-prefix-at-the-last-prefill-step) | [Return times](tables/project-switching/laststep_summary.csv) |
| How do three files compete for space? | [Three files](#three-changing-files-in-a-terminal) | [Projects](PROTOCOL.md#three-files-in-the-packaged-client) | [Visits](tables/file-rotation/terminal_projects.csv) |
| Can two growing chats resume? | [The two-token miss](../FINDINGS.md#2-save-a-state-the-next-turn-can-use) · [Six more switches](#six-more-switches) | [Conversation replay](PROTOCOL.md#keeping-both-histories) | [Turns](tables/growing-chats/return91_pairs.csv) |
| Can the original function supply a draft? | [Edits in a terminal](#does-that-carry-over-to-new-edits-in-the-terminal) | [Source drafts](PROTOCOL.md#fresh-edit-commands) | [Commands](tables/source-drafts/terminal_edits.csv) |
| Where should a Python completion start? | [Exact edits](#where-should-a-python-completion-start) | [Name prefixes](PROTOCOL.md#beginning-the-answer-with-a-function-name) | [Interactive comparison](explorer.html#function-start) |
| Which source files should go last? | [Nine planned edits](#moving-three-files-before-the-first-question) | [Project order](PROTOCOL.md#changing-file-order-before-editing) | [Changes](tables/project-layout/arrange_pairs.csv) |

[06 · Changing files](../pdf/06-changing-files.pdf) · [07 · Completions](../pdf/07-python-completions.pdf) · [08 · Project layout](../pdf/08-project-layout.pdf) · [09 · Chat checkpoints](../pdf/09-chat-checkpoints.pdf)

[Installed client checks](#installed-client-checks) · [Accuracy checks](#what-did-we-check-for-accuracy) · [Reading the data](#reading-the-timing-data) · [Serving findings](../FINDINGS.md)

## What to expect in the file client

We measured [Focus](CHAT.md) on a changing document. In `--chat --context FILE` type `:reload` after saving the file. A change clears the conversation so that the model sees the updated file without old answers in its prompt.

| First input | First read | New question | Late edit | Undo edit | Writing, tok/s | Copying, tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | 13.78 s | 67 ms | 1.44 s | 64 ms | 163.0 | 306.3 |
| 49,152 | 22.91 s | 85 ms | 1.83 s | 78 ms | 140.5 | 277.8 |
| 65,536 | 33.55 s | 95 ms | 2.28 s | 90 ms | 141.1 | 253.9 |

These are measurements on one loaded server. The first four timing columns end at the first visible text. Writing and transcription rates measure one stream after its first output group. All three lengths used four drafts per verification. The 30 requests took **100.74 seconds** combined, down from 179.69 seconds on the original service. All 21 retrieval and transcription checks passed. Of the nine writing replies, 8 changed. The timing files label this configuration `edge`. [Per-request timings](tables/overview/requests.csv) · [Profile comparisons](tables/overview/runs.csv)

**Starting from a stopped server costs extra.** Across 81 recorded launches of the different configurations the API took 36 to 117 seconds to start, followed by 0.87 to 7.18 seconds of generation warmup. The host also runs build jobs. These samples do not isolate the effect of any single configuration on startup. [Readiness reports](data/starts.json)

## Detailed comparisons

<details>
<summary>Preloading, switching tasks and checking fresh answers</summary>

### Reading the file while you type

A 65K attachment took about **33 seconds** to read. [Focus Ready](PRELOAD.md) can start this work when a chat opens. If you already have the question ready, the extra request is usually skipped. If the read has started, the client finishes it before sending the full question. It discards the one token that the preload generates. The first turn the model sees in conversation is still your own.

| Input | Wait after 10 s typing, ordinary chat | With `--preload` | Saved after Enter | Reused |
|---:|---:|---:|---:|---:|
| 32K | 13.543 s | 3.784 s | 9.759 s | 32,704 |
| 49K | 22.537 s | 12.865 s | 9.672 s | 49,088 |
| 65K | 33.114 s | 23.378 s | 9.736 s | 65,472 |

After 38 seconds of typing, first text with preload took **79 ms at 32K, 81 ms at 49K and 90 ms at 65K**. The ordinary 65K command took 33.096 seconds after Enter. The earlier read still cost 33.275 seconds on the running server. With immediate input, the same file took 33.146 and 33.165 seconds. The 150 ms grace period let the client skip the extra request on the immediate run.

Use `python3 -SB ask9.py demo --context samples/project-65536.txt --chat --keep-file --preload --gaps` in the new client directory after the server is ready. Select the attachment when you know which file you want to ask about. Using the flag for an already prepared question gives the GPU little to do in advance.

Each pair used two fresh cache namespaces. Each command also asked a second question. The delays are scripted and each cell has one measurement. The time from Enter includes any remaining wait for the initial read. The [original clocks](tables/overview/typing_commands.csv) and [pairs](tables/overview/typing_pairs.csv) also report time from starting the command. [Check every prefix](tables/overview/typing_cache.csv) · [Reproduce the timing](PROTOCOL.md#start-a-chat-before-the-question-is-ready)

### Switching between code questions and edits

We ran 48 fresh client processes against a single server. For each archive, two isolated cache namespaces represented two open files. A question opened one copy and a function edit opened the other. We asked the same question and requested the same edit in the opposite order on the other copy. Each command received the entire attachment and no previous conversation.

| Archive | Reused a prefix on return | Median first text on return | Slowest first text on return | All return commands |
|---:|---:|---:|---:|---:|
| 32K | 14/14 | 130 ms | 234 ms | 5.48 s |
| 49K | 14/14 | 189 ms | 348 ms | 7.96 s |
| 65K | 11/14 | 259 ms | 32,840 ms | 111.99 s |

At 65K three reloads took **101.99 seconds**. In each case all three recurrent states and the last attention block were still present. Between five and seven earlier attention pages were missing. Once both complete paths survived, each of the last ten commands reused at least 64,576 tokens. The [command clock](tables/project-switching/mixed_summary.csv) includes Python startup and file I/O. The table excludes the two initial reads at each size and reports the time between requests separately in the CSV.

**The answers can change.** Of the [24 paired tasks](tables/project-switching/mixed_pairs.csv), all twelve edit pairs and ten of twelve question pairs gave identical replies. Only 12 of 24 individual edits exactly matched the requested change. Only 16 of 24 questions were correct. A cache hit confirms that a prefix was reusable. It says nothing about the answer.

For example, the 32K archive contains `def book(name, folder)`. On a fresh read the model correctly identified the last positional parameter after 13.92 seconds. After an edit in the other namespace, it answered `parts` in 59 ms. In a separate [control](tables/project-switching/repeat_questions.csv), both fresh reads returned `folder` and all 16 warm repeats returned `parts`. Disabling tokenization reuse on the CPU had no effect on these answers. For `suffix`, the eight warm questions following a preload or edit correctly returned `extra`. The eight following an ordinary question returned `suffix`. These two functions were chosen because of their disagreements.

[Inspect the commands](tables/project-switching/mixed_commands.csv) · [Check the first 37 requests against an interrupted run](tables/project-switching/mixed_cut.csv) · [Reproduce the comparison](PROTOCOL.md#alternating-questions-and-edits)

### Does a fresh read improve the answer?

In a [192-command comparison](tables/project-switching/recheck_commands.csv) we opened every question once in isolation, then asked it again after loading the project with an edit or a preload. We also tried a fresh cache for each opening with reuse limited to the end of a complete 4,032-token prefill chunk. We kept the whole input. The final portion ran again on the GPU.

| Archive | Correct on first read | Correct on ordinary returns | Agreed with first read, ordinary / limited | Median first text on return, ordinary / limited |
|---:|---:|---:|---:|---:|
| 32K | 9/12 | 18/24 | 20 / 24 of 24 | 66 / 389 ms |
| 49K | 5/12 | 10/24 | 23 / 24 of 24 | 95 / 274 ms |
| 65K | 7/12 | 14/24 | 24 / 24 of 24 | 90 / 206 ms |

Limiting reuse reproduced all 72 fresh answers. Ordinary reuse matched 67. **Both policies got 42 right.** All four cases that changed correctness concerned the two functions above. Two correct answers became wrong and two wrong ones became correct. On 24 additional functions a single comparison disagreed, and both answers were wrong. At 65K the model missed the same five parameters after every opening.

The extra work raised median first text from 89 to 274 ms overall. The 72 warm commands took 11.64 seconds with ordinary reuse and 26.71 seconds with the limit. We kept ordinary reuse in the packaged client. [Compare each answer](tables/project-switching/recheck_pairs.csv) · [See the split between previous and additional questions](tables/project-switching/recheck_summary.csv) · [Replay](PROTOCOL.md#do-warm-and-fresh-reads-agree)

</details>

<details>
<summary>Project layout, function lists and the cost of switching files</summary>

### Where to put a Python function index

The [file tool](ORDER.md) can repeat all module-level Python signatures after the last file. The same list serves every question about an archive, with the entire project still present. At 65K this adds 1,913 tokens. The first command took 1.44 seconds longer. On a return the median time to first text was 84 ms with either layout.

| Archive | Correct, plain / front / end | Added tokens | Total seconds, plain / front / end |
|---:|---:|---:|---:|
| 32K | 17 / 19 / 23 | 963 | 17.54 / 17.79 / 17.66 |
| 49K | 15 / 22 / 21 | 1,339 | 26.43 / 27.30 / 27.31 |
| 65K | 16 / 15 / 19 | 1,913 | 36.88 / 38.05 / 38.30 |
| All | **48 / 56 / 63** | — | 80.85 / 83.14 / 83.28 |

Each cell includes one opening and 24 questions on the already loaded project. The end index fixed 15 errors and lost zero correct answers. On the 36 additional functions we had yet to ask about, it produced 33 correct answers against 27 without the list. All three layouts answered each question once. The function name and path were supplied. Anyone who just wants the parameter name could get it directly from Python’s parser.

**That gain was specific to the parameter question.** We kept all 70 of the same functions containing at least one call. Asked for the first call in the body, Qwen returned the correct name on [3 of 70 plain prompts and 4 of 70 indexed ones](tables/project-layout/body_summary.csv). We counted 19 and 20 responses respectively that hit the 24-token limit. The index does not show which call comes first.

**A shorter question cut the wait, with poor accuracy.** We tested those same 70 first-call questions on the full unindexed projects. Each of the three files opened once. All 210 questions reused a prefix.

| Wording | Exact names | Hit the output limit | Tokens out | Median first text | 70 commands |
|---|---:|---:|---:|---:|---:|
| Original | 3 | 19 | 582 | 113 ms | 16.47 s |
| Brief | 6 | 0 | 164 | 91 ms | 11.93 s |
| Brief with the named function repeated | 18 | 0 | 165 | 271 ms | 26.85 s |

The three shared openings took another 68.82 seconds. All original replies matched the first run. Repeating the full definition fixed 14 brief answers and broke two. Even with that help the model missed most questions. [See each comparison](tables/project-layout/locate_pairs.csv) · [Timing and lengths](tables/project-layout/locate_summary.csv)

[Inspect all 72 questions](tables/project-layout/declaration_pairs.csv) · [See both subsets](tables/project-layout/declaration_summary.csv) · [How the questions were chosen](PROTOCOL.md#repeating-every-module-level-function-declaration)

### Moving three files before the first question

We marked three files likely to change, moved them to the end once, and left the rest in order. Each session reads the entire archive, asks for a Python default argument, changes it, asks again, then restores it and checks the answer again. We did this for five files including two we had left in place. The script uses regular block verification and sends a fresh attachment for each question.

| Archive | Three planned changes, original → moved | Two other changes, original → moved | All 15 commands, original → moved | Correct, original → moved |
|---:|---:|---:|---:|---:|
| 32K | 23.21 → 5.63 s | 21.95 → 23.19 s | 60.48 → 43.88 s | 15 → 15 |
| 49K | 46.58 → 8.37 s | 42.73 → 29.52 s | 113.20 → 61.72 s | 15 → 15 |
| 65K | 68.35 → 10.76 s | 65.16 → 65.40 s | 167.80 → 110.37 s | 15 → 13 |

All nine planned changes had reusable prefixes with the new order. Five had lost the entire prefix with the original order. At 65K the change in `track.py` moved from 4.7% to 99.0% of the characters. First text arrived in **3.24 seconds instead of 32.54**. The answer to the changed default was correctly `1762`. Before the change and again after the undo, the model returned `359` for the original value of `1536`. The declaration contains `seed=359, limit=1536`. The model returned the default for the preceding argument. Those two requests account for both errors in the 45 commands.

The two unplanned changes at 65K still lost their prefixes. One was 82% of the way through the attachment. A long common prefix can only help when a matching state survives on the server. Across all three sizes and all commands the time fell by **36.8%**. These times include Python startup and reading the attachment. The [command log](tables/project-layout/arrange_commands.csv) lists attachment writes and checks between commands separately. Each size and layout ran once. The functions recur across sizes.

**Preparing the attachment took [31.35 to 35.06 ms](tables/project-layout/pack_times.csv)** for the three moved layouts on Rake, using medians of five fresh processes per size. At 65K an ordinary attachment took 34.05 ms and moving the files took 35.06 ms. Both wrote 234,455 bytes. Moving the files and appending an index took 118.53 ms and wrote 240,185 bytes. Prepare the file again when its contents change. Reusing the same attachment avoids paying this cost on each question.

**Should we add a signature index as well?** On a fresh server we repeated the moved layout with and without the index. The [45 commands](tables/project-layout/joined_summary.csv) took 219.55 seconds without it and 220.48 with it. The index left both 65K errors in place and added the same two at 49K. It gave 41 correct answers against 43. Both methods got all nine planned changes right. The two [unindexed runs](tables/project-layout/joined_repeat.csv) agreed on every answer. At 65K, `analyse.py` lost a 58,176-token hit and `interactive.py` gained a 52,416-token hit. That changed individual waits by tens of seconds even though the files and their order were identical.

[Pack a local project](ORDER.md) · [Test the index after moving files](tables/project-layout/joined_pairs.csv) · [Inspect each change](tables/project-layout/arrange_pairs.csv) · [Compare all phases](tables/project-layout/arrange_summary.csv) · [Reproduce the runs](PROTOCOL.md#changing-file-order-before-editing)

### How much VRAM do two 65K files need?

Increasing the vLLM memory fraction from **0.88 to 0.90** made room for three missing prefixes. The single-request limit stayed at 131,072 tokens. The reported cache estimate rose from 139,145 to 144,844 tokens. Peak sampled device use increased from 11,251 to **11,495 MiB**. The smallest free reading was 428 MiB.

| Input | Two first reads at 88% / 90% | 14 returns at 88% / 90% | Slowest first text on return at 88% / 90% |
|---:|---:|---:|---:|
| 32K | 27.95 / 27.97 s | 5.48 / 5.49 s | 234 / 239 ms |
| 49K | 45.68 / 45.70 s | 7.96 / 7.95 s | 348 / 342 ms |
| 65K | 66.37 / 66.36 s | 111.99 / **14.47 s** | 32,840 / **395 ms** |

In command four at 65K we asked for a change to `span_trial.tasks`. Both answers exactly matched the requested function. Reusing 64,576 tokens let the client finish in 1.08 seconds instead of 33.53 seconds. Over the 16 commands at that size this single setting saved 97.52 seconds, or 54.7% including first reads. Across all 48 commands the time fell from 265.44 to 167.94 seconds. Separate checks and cooling took another 94.16 and 56.17 seconds.

We restored 0.88 on another fresh server. The [second run](tables/project-switching/pool_repeat_summary.csv) reproduced the same three misses and the 14 returns took 111.97 seconds. All 48 [replies and finish reasons](tables/project-switching/pool_repeat.csv) agreed across the three launches. The 65K references still passed only four of eight questions and two of eight exact edits. A larger pool made these answers arrive faster. Review the result before using an edit.

We also changed the order of the source files in one attachment and used different questions and edits. We tested 90% first. The fourteen [returns with different layouts](tables/project-switching/rotated_summary.csv) took **9.07 seconds at 90% and 106.51 at 88%**. The longest wait for text was 415 ms versus 32.81 seconds. All [sixteen replies](tables/project-switching/rotated_pairs.csv) still agreed. Four questions and five edits were correct. Both attachments contained the same project. These results cover this pair of layouts and this request sequence.

[Run the 90% client](POOL90.md) · [Compare every command](tables/project-switching/pool_pairs.csv) · [Command totals](tables/project-switching/pool_summary.csv) · [Capacity and headroom](tables/hardware/capacity.csv)

### Keeping both files without a larger cache

The same 88% memory setting worked when we extended the cache refresh through the last part of prefill. The [control](active_files.py) refreshes the priority of existing file paths while at least 1,024 input tokens remain. The [change](profile_builder.py) runs that check while any prompt tokens remain. All pages stay evictable, and vLLM still checks the entire prefix. The worker logs each additional opportunity and the number of pages moved.

| 65K trial | Two initial reads | 14 returns | Full reloads | Longest wait on return | Peak memory |
|---|---:|---:|---:|---:|---:|
| Original order, 88% | 66.37 s | 111.99 s | 3 | 32,840 ms | 11,251 MiB |
| Original order, 90% | 66.36 s | 14.47 s | 0 | 395 ms | 11,495 MiB |
| Original order, 88% with final refresh | 66.24 s | 14.56 s | 0 | 387 ms | 11,251 MiB |
| Different order, 88% | 66.19 s | 106.51 s | 3 | 32,810 ms | 11,251 MiB |
| Different order, 90% | 66.01 s | 9.07 s | 0 | 415 ms | 11,495 MiB |
| Different order, 88% with final refresh | 66.21 s | 9.12 s | 0 | 420 ms | 11,251 MiB |

In the first trial the second opening had two extra opportunities, with 524 and 460 prompt tokens left. Both moved 116 inactive pages. By the end of the command **both files still had a complete path**. The ordinary 88% worker retained one. Each of the six saved requests reused 64,576 tokens. Reuse counts on all 58 other commands matched the ordinary 88% runs. Replies and stop reasons agreed on all 64. Both variants made the same errors. These measurements cover the tested layouts and order of requests. A single run cannot resolve the small timing differences between the two settings with no reloads.

**The GPU also used less energy over each complete test.** For all 48 commands across the three sizes, board energy fell from 12.63 Wh to 8.01 Wh (36.6%). The second 65K layout used 8.63 Wh and 3.58 Wh (58.5% less), even though the board drew more power on average in the faster run. We integrated GPU readings from the first sample to the last, including first reads and pauses for hardware checks. These are separate tests on a shared host. The measurements exclude the rest of the computer and server startup. [Elapsed times, samples and power](tables/hardware/session_power.csv) · [Method](PROTOCOL.md#board-energy)

[Run Last Step](LASTSTEP.md) · [48 pairs](tables/project-switching/laststep_pairs.csv) · [Extra refreshes](tables/project-switching/laststep_refresh.csv) · [16 pairs with different layouts](tables/project-switching/final_rotated_pairs.csv) · [Method](PROTOCOL.md#refreshing-a-prefix-at-the-last-prefill-step)

</details>

<details>
<summary>Two growing chats, checkpoint alignment and the 70K limit</summary>

### Two chats without a reset

We put a different 65K release log in each of two terminal sessions. The sessions shared a server and took turns. We asked for a ticket when opening each log, then requested eight pieces of writing per log. Each writing prompt was followed by a lookup. Both conversations kept their entire histories. At the end each client was sending about 71K tokens. The following times cover all 34 turns on a loaded server, including the two initial reads. Only the 18 ticket answers have references.

| Setting | Reloads on 32 returns | Tickets correct | Output tokens | Client time | Checks and waits |
|---|---:|---:|---:|---:|---:|
| 88% | 6 | 18/18 | 9,953 | 364.77 s | 81.47 s |
| 88% with final refresh | 6 | 18/18 | 9,953 | 364.81 s | 177.57 s |
| 90% | 2 | 18/18 | 10,080 | 231.74 s | 94.28 s |
| 90% through 73,728 tokens | 0 | 18/18 | 10,080 | 165.60 s | 69.12 s |
| 90% near the recent prompt | 1 | 18/18 | 10,009 | 187.51 s | 70.12 s |
| 90% before the chat marker | 0 | 18/18 | 10,009 | **152.09 s** | 67.06 s |

**The conversations diverged on turn nine.** The same prompt produced 214 and 224 tokens. Of 34 turns, 12 shared identical histories and 10 also matched in reply, stop reason and output length. The ten matching turns took 76.19 and 76.29 seconds. They included both initial reads. Eight writing replies reached the 896-token cap in each run. The [full sessions](tables/growing-chats/growing_summary.csv) tell us about waiting in this workload. They cannot establish how much faster either worker would run the exact same conversation.

**The final refresh helped when switching files, but it did nothing for these growing chats.** At 88%, all 34 [replies and reuse counts](tables/growing-chats/growing_final_pairs.csv) matched. Both runs lost all six of the same prefixes. On turn 17, with just 54 input tokens left to process, the [last refresh](tables/growing-chats/growing_final_refresh.csv) found no inactive pages it could move. By the end of the turn neither file had a complete path. The next switch, on turn 21, took about 34 seconds to show text.

**The last two stalls occurred after the rule had switched off.** At 90%, the first complete miss came at 68,909 input tokens. We extended the rule for existing file paths from 68,608 to 73,728. With the same memory allocation, the two [previous misses](tables/growing-chats/extended_pairs.csv) each reused 65,280 tokens. The wait for first text fell from 35.70 to 2.61 seconds on turn 29 and from 36.46 to 3.51 seconds on turn 33. Both comparisons had the same prompt and history up to the measured turn. Both writing replies changed.

After the two opens, [32 commands](tables/growing-chats/extended_summary.csv) took 99.19 instead of 165.29 seconds. Each run produced 10,066 tokens on those commands. In the new run three writing replies changed and four later prompts had different histories. Only one of the two paths remained after turn 33. The last request continued with the same log. A switch back could still have been slow.

**A checkpoint can be two tokens too late.** Looking for a more recent state got 15 of the 16 writing prompts streaming in under 200 ms. But the last switch took 36.49 seconds to show text. The previous question on that log, turn 28, ended at 69,954 tokens. The worker kept a state at 69,952. We [retokenized the history](tables/growing-chats/marker_tokens.csv) and found that turn 33 shared only 69,950 tokens. The four IDs for the empty thinking marker at the end of the old prompt had disappeared.

**[Test the earlier checkpoint](PRIOR90.md) on the 90% setting.** We looked for the last available state before the marker. On the same input as the earlier slow turn, the new worker reused 68,992 of 70,008 tokens. First text arrived in **801 ms**. The complete 896-token answer took 8.59 instead of 43.48 seconds. Turn 33 was the [only reuse count and reply to change](tables/growing-chats/marker_pairs.csv). Both runs passed all 18 ticket checks. The changed writing has no quality score.

After the initial reads, the [32 returns](tables/growing-chats/marker_summary.csv) took 85.64 instead of 120.54 seconds. Median delay rose slightly from 168.5 to 174.5 ms. The longest delay fell to 801 ms. Measured [GPU board energy](tables/hardware/session_power.csv) including checks and pauses for the full 34 turns fell from 8.82 to 7.17 Wh. At the end just one of the two paths remained, so the next switch could still require a full read. See [Note 9](../pdf/09-chat-checkpoints.pdf) for the timing controls.

#### Same prompts, different cache rules

We replayed all 34 prompts with the **same document, question and conversation history** on each 90% worker. The client timed and kept the full generated answer, then used the original recording when preparing the next input. The original worker repeated all 34 answers and hit lengths, including the two stalls. Both later variants used the longer priority interval.

| Rules used on 32 returns | Reloads | Median first text | Longest wait | Sum of waits | After first text | Complete replies |
|---|---:|---:|---:|---:|---:|---:|
| File, through 68,608 | 2 | 480.5 ms | 36,441 ms | 90.435 s | 74.804 s | 165.239 s |
| File, through 73,728 | 0 | 488 ms | 3,513 ms | 24.526 s | 74.911 s | 99.437 s |
| Recent question, through 73,728 | 0 | 169 ms | 803 ms | 10.871 s | 75.103 s | 85.974 s |

**Almost the entire 48% saving came before the first text.** The last worker generated 19 more tokens than the first and took 0.30 seconds longer after streaming began. The time for the two initial reads was 66.396 to 66.625 seconds combined. Every worker answered all 18 ticket checks correctly. Relative to the recording, three writing replies changed with the longer interval and ten with the recent question. None of these saved inputs selected a checkpoint inside the marker.

[All three replays](tables/growing-chats/fixed_summary.csv) · [Match each request](tables/growing-chats/fixed_pairs.csv) · [Inspect the generated text](tables/growing-chats/fixed_commands.csv)

#### Deliberately testing the boundary

We chose eight different offsets in each of two new logs and asked about a ticket on every turn. All 20 questions and answers matched across the two workers. The [16 measured returns](tables/chat-alignment/alignment_pairs.csv) had identical input token IDs, including the preceding question on the same log. The other four turns opened the files and supplied extra records.

| Priority rule | Full reloads | Median first text | Longest wait | 16 returns | All 20 replies |
|---|---:|---:|---:|---:|---:|
| Recent question | 5 | 299 ms | 36,417 ms | 187.49 s | 259.12 s |
| Before the marker | 0 | 302 ms | 2,686 ms | 8.83 s | 80.94 s |

This [stress test](PROTOCOL.md#two-new-logs-with-controlled-alignments) deliberately overrepresents the problematic lengths. The median hardly moved. Of six cases where the first rule selected a checkpoint beyond the common text, four reloaded and two reused an older checkpoint. A fifth reload occurred exactly at the last common token. A key in this worker also covers the following token. [Timing by offset](tables/chat-alignment/alignment_summary.csv) · [Previous and current prompts](tables/chat-alignment/alignment_tokens.csv)

**Saving the right state was faster than searching for it afterwards.** Checking the extra token in the key alone changed no hit lengths. In the [next run](tables/chat-alignment/alignwrite_pairs.csv) we also asked for a checkpoint during prefill on the eight prompts where that token or the marker would be lost. The worst first-text time across the 16 returns fell from **2,689 to 318 ms**, and complete replies took **5.49 instead of 8.72 seconds**. All 20 answers agreed. One return accounted for 2.43 of the 3.23 seconds saved. With initial reads and setup included the total fell from 80.42 to 77.17 seconds. The [key comparison](tables/chat-alignment/key_offsets.csv) separates the extra token from the four-token marker. A new checkpoint can cost time even if the user never comes back.

[Inspect each turn](tables/growing-chats/growing_pairs.csv) · [See the prompts and replies](tables/growing-chats/growing_commands.csv) · [Reproduce the workload](PROTOCOL.md#keeping-both-histories)

#### Six more switches

**A correct answer in 799 ms hid a problem on the next turn.** When we ran the 90% worker again, [all 34 inputs, replies and reuse counts](tables/growing-chats/return90_pairs.csv) matched. At the end of turn 34 one of the two file paths was gone. We asked for three previously unqueried tickets on each log. Turns 35 and 36 had to read the full prompts, taking **36.96 and 37.05 seconds** to start. After that both paths were available and the four remaining waits were 168, 160, 96 and 106 ms. The median of 164 ms missed both stalls.

We then cut the prefill workspace from 256 MiB to 128 MiB, raised the GPU memory fraction from 0.90 to 0.91 and kept the marker rule. vLLM's estimate rose from 144,844 to 147,693 tokens. Peak usage rose by **6 MiB**. On the same 40 prompts the two workers produced identical replies. The change removed both reloads while barely affecting the first 32 returns.

| Setting | Peak MiB | Opens | Next 32 | Last six | Longest of six | All 40 | Tickets |
|---|---:|---:|---:|---:|---:|---:|---:|
| Four heads at 90% | 11,495 | 66.40 s | 85.50 s | 74.97 s | 37,052 ms | 226.88 s | 24/24 |
| Two heads at 91% | 11,501 | 67.08 s | 85.61 s | 1.10 s | 158 ms | 153.79 s | 24/24 |
| Also save a checkpoint | 11,501 | 66.22 s | 84.72 s | 1.08 s | 155 ms | 152.02 s | 24/24 |

Client time includes the full response. Comparing the first two settings, it fell by 32.2% across 40 requests. The full exercise, including readiness and cooling checks, took 306.30 and 220.07 seconds. The two runs used an estimated 10.69 and 7.20 Wh at the GPU board. These are single runs under different CPU loads. Both chats use synthetic logs and all 16 writing tasks are ungraded.

For this memory comparison, start with [the two-head client](RETURN91.md). The third configuration, [Turn 91](TURN91.md), requested an extra checkpoint on turn 28. That turn took 36 ms longer to show text. On turn 33 the worker reused 896 more tokens and the wait dropped from 814 to 158 ms. The answer changed on that writing task and four later inputs differed. The third worker answered all tickets correctly. All 40 responses took 152.02 seconds, just 1.77 seconds less than the second configuration. [Compare the added hint](tables/growing-chats/turn91_hint_pairs.csv).

[40 matched pairs](tables/growing-chats/return91_pairs.csv) · [Token receipts](tables/growing-chats/return_tokens.csv) · [Client totals](tables/growing-chats/return_summary.csv) · [Elapsed time and energy](tables/hardware/session_power.csv) · [Reproduction steps](PROTOCOL.md#switching-again-after-turn-34)

</details>

<details>
<summary>Installed clients and terminal measurements</summary>

### Installed client checks

On the installed [Return 91](RETURN91.md) client, we asked for a function's default timeout three times in one chat. It answered `120` each time. The 64,682-token opening prompt took **32.76 s** to show text. The next two questions reused 64,640 tokens and took **122 and 134 ms**. [Read the transcript](data/installed/main65-chat.txt).

| Check on a loaded server | Last Step | Return 91 |
|---|---:|---:|
| First text on a fresh 65K log | [33.75 s](data/installed/step65-file.txt) | [33.18 s](data/installed/main65-file.txt) |
| First text after editing near the end | 2.25 s | 2.25 s |
| Exact function edit, complete reply | [33.90 s](data/installed/step65-edit.txt) | [33.52 s](data/installed/main65-edit.txt) |
| First text after one second of typing during preload | [32.10 s](data/installed/step65-preload.txt) | [31.66 s](data/installed/main65-preload.txt) |
| One short essay, including the initial wait | [194.0 tokens/s](data/installed/step65-essay.txt) | [193.6 tokens/s](data/installed/main65-essay.txt) |

Both servers passed all five log questions. The essays were ungraded. Each cell is a single observation. Preloading overlaps the read with time spent typing. It helps most when you take a while to write your question.

Starting the API took [74.49 s](data/installed/step65.status) and [52.60 s](data/installed/main65.status), respectively, plus about a second of warmup. The CPU cutoff interrupted an earlier Return 91 launch. We kept the cutoff in place for the retry. [Method and host load](PROTOCOL.md#checking-the-installed-clients) · [Temperature samples](data/installed/temperatures.csv) · [Interrupted launch](data/installed/cutoff.txt)

### In the terminal

We also ran the packaged [file exercise](CHAT.md#try-a-long-file) as the serving user. Each server answered all 15 questions correctly. We opened the logs in increasing size order on each fresh server. Here the follow-up includes the earlier conversation. After that we reset the conversation, changed a ticket and undid the edit.

| Client | Initial input | First token | Chat | Reset | Edit | Undo |
|---|---:|---:|---:|---:|---:|---:|
| Focus | 32,767 | 13.877 s | 100 ms | 65 ms | 1.423 s | 65 ms |
| Focus | 49,151 | 22.578 s | 109 ms | 79 ms | 1.808 s | 79 ms |
| Focus | 65,535 | 33.174 s | 120 ms | 92 ms | 2.255 s | 92 ms |
| Focus8 | 32,767 | 13.663 s | 104 ms | 71 ms | 1.965 s | 70 ms |
| Focus8 | 49,151 | 22.579 s | 114 ms | 86 ms | 1.808 s | 86 ms |
| Focus8 | 65,535 | 33.090 s | 139 ms | 105 ms | 2.253 s | 108 ms |

Every time starts at prompt submission and ends with the first reported token. At the recorded millisecond precision the first visible text arrived at the same time on these short answers. The clock includes client setup and measuring the question. It excludes model startup, launching Python, reading the local file and typing. The terminal formats the question slightly differently from the earlier HTTP trial. The first query is one token shorter. Each table cell is a single observation. [Raw client output](data/focus/client.txt) · [INT8 output](data/focus8/client.txt) · [Reused tokens and times](tables/overview/client.csv) · [Launch times and temperatures](tables/hardware/client_environment.csv)

A [CPU cutoff](PROTOCOL.md#measurements) stopped the first Focus8 attempt between inputs. We kept the first ten answers separately. The complete client comparison uses the rerun. Both installations used the foreground supervisor. It reads sensors on this machine and can stop its own process group. It cannot control the temperature of unrelated work.

</details>

<details>
<summary>Shared pages, the original tuning run and recurrent state reuse</summary>

## Where did the last 65 milliseconds go?

On repeat questions, a shared prefix can end part way through a page in the attention cache. The worker copies that page so it can safely append new tokens. We saw one copy operation describe 82,976 separate pieces of data. Visiting the axes of each dense page in memory order covered the same bytes in 68 pieces.

This change brought the two 65K follow-ups from 163 and 165 ms to 99 and 98 ms. **All 30 replies stayed byte-identical** to the previous BF16 service. The change helps requests that copy a shared page. Reading a fresh file still involves processing every input token. At 32K the first read actually took longer on this run, 14.65 seconds compared with 13.77. [How to reproduce the copy problem without a model](PAGE_COPY.md) · [Request pairs](tables/page-copy/copy_pairs.csv)

The same change also helps the 8-bit cache. On the same three file sizes, first text on a new question fell from 220, 230 and 246 ms to **81, 93 and 107 ms**. All 30 replies matched the earlier INT8 run. The initial read at 65K still took 33.44 seconds. [Compare the profiles](tables/overview/main.csv)

On a second test we [randomized the planner inside one running worker](tables/page-copy/within.csv). Each prompt had 32 fresh tokens. If the hit ended part way through a page, the new path gave earlier text on all 36 BF16 pairs and all 36 INT8 pairs. Median paired savings were 66 and 135 ms. With a hit on a whole page, neither path performed a copy. Median paired savings were under one millisecond.

## What did the first round of tuning change?

| First input | Original first read | Tuned first read | Tuned follow-up | Original late edit | Dense late edit | Tuned late edit | Tuned reused |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | 14.01 s | 13.74 s | 183 ms | 14.05 s | 2.39 s | 1.49 s | 29,952 |
| 49,152 | 23.83 s | 23.13 s | 225 ms | 23.75 s | 3.01 s | 1.92 s | 46,080 |
| 65,536 | 35.43 s | 34.14 s | 276 ms | 35.28 s | 3.69 s | 2.42 s | 62,208 |

Original is the Note 5 BF16 service. Tuned is the first configuration with all the attention and checkpoint changes, tagged `aligned` in the timing files. We used one loaded server per configuration and one sequence of independent questions per length. Each number measures time to first **visible text**, including the client's extra token-count request where used. Each follow-up cell is the median of two different questions. Each edit changes the number for the release about 95% through the records. The question becomes one token shorter. The original service already uses prefix caching and the [file boundary hint](../context/junction.py). It missed the edited prefix on all three files.

The simplest improvement is one [vLLM 0.36.0 setting](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/cache.py), `--prefix-cache-retention-interval None`. We call this **Dense**. It held on to more of the states already computed during prefill. All 30 replies stayed byte-identical. The tuned configuration for this comparison adds changes to checkpoints and attention. The 21 scored replies still passed, while all nine open-ended answers changed. Total request time for this specific mixture fell from 179.69 to 105.91 seconds. Each configuration incurred three first reads. [All configurations and rates](tables/overview/main.csv) · [Exact requests](workload.py)

## Why an unchanged prefix can be expensive

Qwen3.5 has both recurrent and full-attention layers. A reusable prefix needs keys and values along with the recurrent state at the matching point. A state saved beyond the edit cannot be run backwards. If the last surviving state is at token 32,256, a 64,684-token request must process the remaining 32,428 tokens.

* **Position.** The scheduler fits seven blocks of 576 tokens in a regular 4,096-token budget. Where vLLM already saves one extra interior state, [midpoint.py](midpoint.py) moves it from the sixth block to the third. Under a uniform edit position that minimizes expected reprocessing, tied with the fourth block. This does not improve every possible edit.
* **Eviction.** In the [twelve revisions](edits.py), edit 10 reused 56,448 tokens. Edit 11 changed the file just before that point and lost the entire prefix. [refresh.py](refresh.py) updates earlier checkpoints' place in the eviction queue only for a hit at a 576-token boundary. Edit 11 then reused 54,144 tokens. The twelve answers took 44.39 seconds combined, down from 70.57, excluding the initial read.
* **Failure.** An earlier version updated those priorities on every hit. During its [width sweep](data/retained/partial.txt) one request reused only 64,512 tokens. The old benchmark stopped before writing row 13. The 12 completed rows remain in [partial.trace](data/retained/partial.trace). Later sweeps keep every result and count how often reuse fell below 65,280.
* **Correctness.** Both twelve-edit runs returned the same 11 correct tickets and the same wrong one. The model chose the harbour release, 115844, instead of juniper, 640089. A [fresh cache namespace](data/aligned/cold.trace) with zero reused tokens gave the same wrong answer. This single observation rules out a stale checkpoint as a necessary cause of the error.

The implementation uses vLLM's existing token hashes and reference counts. It never reports an unverified cache hit or substitutes tokens. The experiments relate to [Marconi](https://arxiv.org/abs/2411.19379) and [HiState](https://arxiv.org/abs/2610.41508). They focus on the cache layout of one vLLM version and one model.

</details>

<details>
<summary>Cache eviction, energy use and three changing files</summary>

## Keeping a way back to the last file

One 65K log can leave room for dozens of intermediate snapshots. Open another 65K log and the oldest attention pages can disappear before you return. We compared two ways to manage this trade-off. Both use the same temporary attention buffer.

* [FIFO](admission.py) gives lower eviction priority to inactive, complete intermediate recurrent states during a first read. It let us switch twice between two 65K files and get both new answers in under 0.3 seconds to first text. It also lost **every** reusable token on the last four of twelve successive edits to a different document.
* [Recent](recent.py), the policy used in Focus, looks up the keys needed to revisit the previous request during a substantial new prefill. It updates priority only if the required blocks are still available. It releases each temporary reference immediately. It preserved a prefix on all twelve edits. The 42.39 seconds on Focus include all twelve replies and exclude the initial file read.

**Switching between two 65K logs** took 94 and 96 ms to first text on the two returns. We also introduced a third 32K log. The three files together exceed the 147,644 tokens of cache capacity reported by the server. Two of the last three returns needed another read. The full eight requests took 128.87 seconds on Focus, 136.71 on the original service and 199.57 on the first tuned version. All three services answered every question correctly. [Follow each switch](tables/file-rotation/rotation.csv)

With the larger INT8 cache and the same change to copying, **Focus8** kept all three files available. The five return visits started in 110, 109, 100, 113 and 76 ms. Including all three first reads and all answers, the eight visits took 81.87 seconds. On the 27 Python lookups below it took 188.86 seconds and got the same answers as BF16.

### How much does a partial hit save?

We kept Focus's 294 blocks. During a switch we tried to keep the shorter file intact and [a checkpoint up to three fifths of the way through the longer file](revisits.py). Returning to A reused **38,016 tokens** and produced first text in 16.77 seconds, down from 33.51. The final return to C still missed. All eight replies were correct. Requests totaled 110.90 seconds, compared with 128.87 on Focus.

[Elapsed time](tables/hardware/elapsed.csv) on this run was 117.85 seconds. That includes 6.22 seconds waiting for the GPU to cool and 0.74 seconds for other checks and intervening work. The full series of twelve edits to a separate file took 43.26 seconds excluding its first read. Eleven replies were correct, matching Focus. [Priority updates](tables/file-rotation/paths.csv) · [Sensor readings](data/history/watch.csv)

### Why a larger BF16 cache still missed

We changed two things together. We [raised the memory fraction](profile_builder.py) from 0.88 to 0.91 and gave up the temporary workspace for contiguous prefill. The pool grew from 294 to 312 blocks. We also tried to keep two complete paths to previous files instead of one. We expected both to fit when reading the third file. The first four steps refreshed 120 blocks for A. By step five, the server could no longer refresh them. Returning to A took 33.80 seconds. The eight requests took **129.76 seconds**, slightly longer than Focus. All eight answers were correct.

[The first estimate](resident.py) allowed eleven blocks for temporary work, including a shared empty block. In this configuration vLLM reserves eight draft positions for each of three recurrent groups. The slots alone need 24 blocks even on a request using only four drafts. The [trace](tables/file-rotation/paths.csv) shows the loss of the older path. It does not tell us which individual eviction broke it.

### Keeping three files in BF16

For the same questions, we tried a [four-slot worker](profile_builder.py). We reduced the maximum draft count from eight to four, reduced the maximum simultaneous requests from six to four, raised the memory fraction to 0.93 and tracked one complete checkpoint per file. The memory pool reached 329 blocks. The estimate for opening the third file was now 311, including twenty for temporary work. All eight steps of its prefill could still refresh the 117 blocks of A.

The three first reads took 81.47 seconds, including replies. **The five returns together took 0.73 seconds**, compared with 47.80 on Focus. The total fell from 128.87 to 82.20 seconds. All eight answers were correct. [Request timings](tables/file-rotation/rotation.csv) · [Block counts](tables/file-rotation/paths.csv)

This is a research configuration. It left just 354 MiB of free GPU memory in the recorded rotation and edit run. Limiting the reservation to four drafts precludes the six used for normal code edits and the seven we tried for transcription. On the separate twelve changes to one file it took 44.09 seconds compared with 42.39 on Focus, with the same eleven correct answers. Focus8 also kept all five return visits fast, with more room available and a change in numerical precision.

### Does ReplaySSM help here?

The vLLM ReplaySSM worker reported room for 163,840 tokens. That is exactly the sum of the three first inputs. It still missed on the last two visits. The eight requests took **127.71 seconds** compared with 128.87 on Focus. All eight answers matched. The four-slot worker with the two-file priority rule did better in this rotation.

On the 30 requests about a single file at a time, ReplaySSM took **100.675 seconds** compared with 100.736 on Focus. All 21 checked replies matched and passed. All nine ungraded writing replies changed. Both services passed the same 37 of 60 short checks. The small time differences on separate servers give little reason to change the default. ReplaySSM also changed the page size and slot reservation. [Configuration and startup limit](PROTOCOL.md#additional-bf16-trials) · [Measurements](tables/overview/runs.csv)

### What part of the saving came from the eviction rule?

We kept the same four-slot BF16 worker running and varied which earlier files got priority. The control refreshed the most recent file. The alternative also refreshed one older file when the space estimate allowed it. Each policy started with fresh cache keys. We reversed their order for the second set of logs.

| Log order | Return hits, one path | Return hits, two paths | One path, all visits | Two paths, all visits |
|---|---:|---:|---:|---:|
| ABCABCABC | 0/6 | 6/6 | 244.18 s | 82.61 s |
| ABABCACBC | 4/6 | 6/6 | 137.93 s | 81.26 s |
| Both sets | 4/12 | 12/12 | 382.11 s | **163.87 s** |

**All 18 replies were identical and correct.** The twelve returns took 220.49 seconds with one path and 1.63 with two. The six initial reads took 161.62 and 162.25 seconds respectively. The improvement depends on returning to files that still fit together. Even a large enough cache can discard the start of a file while computing the end of another. [Compare visits](explorer.html#switching) · [Results](tables/file-rotation/switch_summary.csv) · [All pairs](tables/file-rotation/switches.csv) · [How we checked the flags](PROTOCOL.md#checking-which-eviction-rule-ran)

### Did it also save energy?

The same 18 visits used an estimated **17.12 Wh with one path and 7.39 Wh with two**, a reduction of 57% on the GPU board. Both averaged about 161 W while the sequence ran. Keeping the extra file shortened the time at high power. The fan still reached 67% with two paths. Our readings cover the GPU board and exclude the rest of the computer and server startup. We did not measure sound levels. [Power and fan readings by sequence](tables/hardware/board.csv) · [How we counted](PROTOCOL.md#board-energy)

### Why remembering two file ends can still fail

What if we save a change in each file before returning to it? We interleaved three Python archives, changing a timeout from 120 to 283 near the end of each one and then restoring all three. Every visit asked for the current timeout. **Keeping the two previous file ends saved no work on the six returns.** They were now beyond the first changed token. Giving priority to up to four earlier recurrent states on each path let the server reuse between 29,952 and 61,632 tokens on every return.

| Priority on a single BF16 worker | Return hits | Six returns | All nine requests | Cooling | Elapsed |
|---|---:|---:|---:|---:|---:|
| Previous file end | 0/6 | 139.56 s | 209.76 s | 45.52 s | 255.99 s |
| Two file ends and earlier states | 6/6 | **11.32 s** | **81.11 s** | 45.52 s | 127.33 s |
| Two file ends | 0/6 | 139.54 s | 209.37 s | 84.79 s | 294.80 s |

All 27 answers were correct and matched across policies. The columns show summed request time and elapsed time for each sequence in execution order. Elapsed time includes the checks, cooling pauses and gaps between requests. The starting temperature depends on the previous run. The two-file rule with earlier states saved **92% of request time on edits and undos** and 61% including first reads. The first reads themselves took about 70 seconds in all three runs.

An earlier run in reverse order also gave six return hits instead of zero. We found that a priority list persisted across policies in that run. The repeat above clears that list and uses a different cache namespace for every policy. These are nine specific lookups, including repeated questions and changes near the end. They measure retrieval of a value in code. [See all nine visits](tables/file-rotation/projects.csv) · [Timing with pauses](tables/hardware/elapsed.csv) · [Implementation](anchors.py) · [Protocol and exclusions](PROTOCOL.md#checking-which-eviction-rule-ran)

### Three changing files in a terminal

The [Projects client](PROJECTS.md) exposes this policy as `--checkpoints tail`. We used the packaged client on three synthetic deployment logs. Each command opened a file and asked for its current ticket. We then changed all three tickets near the ends and restored the originals. Tail ran first. The control (`ends`) used the same package on a fresh worker. Both returned **9/9 correct answers**. The server kept the entire 131,072-token limit in BF16 and left only 354 MiB free during both exercises.

| Client setting | Open all three | Six returns | Commands | Checks and pauses | Combined | GPU energy |
|---|---:|---:|---:|---:|---:|---:|
| Tail | 70.61 s | **11.13 s** | 82.19 s | 5.73 s | **87.92 s** | **3.60 Wh** |
| Ends | 70.65 s | 141.02 s | 212.14 s | 36.59 s | 248.73 s | 9.70 Wh |

Open and return times run from submission to the end of the answer. Commands include Python startup and reading the file. We measured the checks before each command separately, including cooling pauses. Combined adds those two columns. The estimated GPU energy covers 87.56 and 248.69 seconds between the first and last power samples, including pauses. Both servers were already warm. The half-second power log caught a GPU peak of 70.72°C with Ends. The supervisor sampled more slowly and saw 70.28°C. Neither reported thermal slowdown.

On the 65,542-token file, Tail reused 62,208 tokens on both returns. First text after editing took 2.39 seconds with Tail and 33.70 seconds with Ends. That is one measurement for a particular late edit. Switching from Ends to Tail saved almost 130 seconds of command time across the nine visits. The deployment logs differ from the Python archives, but both exercises favor changes close to the end. [Try the commands](PROJECTS.md) · [Compare visits](explorer.html#project-client) · [Measurements](tables/file-rotation/terminal_projects.csv) · [Totals](tables/file-rotation/terminal_project_summary.csv) · [Protocol](PROTOCOL.md#three-files-in-the-packaged-client)

### What if the edit location varies?

The late edits above favor recent checkpoints. We tested nine new logs in three sets of three. We changed one line per file and then asked a different question about the changed file. Each file size had one early, one middle and one late change. The three policies ran on the same BF16 worker within each set, with a fresh cache namespace per policy. We rotated the order across sets. **All 81 answers were correct** and the replies matched across policies.

| Priority | Edited files with reuse | Nine edits | All 27 requests | Cooling pauses | Elapsed | Board energy |
|---|---:|---:|---:|---:|---:|---:|
| Two ends | 0/9 | 211.62 s | 424.38 s | 136.51 s | 563.20 s | 20.25 Wh |
| Tail | 2/9 | 173.78 s | 386.40 s | 116.88 s | 505.56 s | 18.34 Wh |
| Spread | **6/9** | **139.60 s** | **352.39 s** | 108.64 s | **463.32 s** | **16.81 Wh** |

Each opening pass cost about 71 seconds. The nine follow-ups per policy took just over one second in total. Spread reduced request time on the edits by 34% relative to Ends and 20% relative to Tail. With opening reads and follow-ups, the corresponding reductions were 17% and 9%. Elapsed time adds checks, cooling and other gaps within a sequence. It depends on run order. On the last set Tail and Spread had identical hit lengths and nearly identical request times, yet their elapsed times differed by 33 seconds.

Spread gives priority to up to four existing states per older file. It chooses the positions that minimize expected replay for a uniformly placed edit, conditional on those candidates surviving. An early state may be gone by the time the client switches files. On the last set, a 65K file changed near token 38,332. The earliest available checkpoint during the first switch was at token 48,384. All three policies reread the whole file.

**Try `--checkpoints spread` for changes in varied positions.** These tests use only nine known edits. They do not tell us which option is best for an arbitrary repository. [Explore the positions](explorer.html#spread) · [Per-visit results](tables/file-rotation/shift_pairs.csv) · [Totals](tables/file-rotation/shift_summary.csv) · [Available states](tables/file-rotation/coverage.csv) · [Selection method](PROTOCOL.md#where-to-keep-earlier-checkpoints)

### Keeping a useful state before the first switch

We gave existing checkpoints priority while the file was still being read. We also started protecting the previous file when just one file had finished. This experimental setting, During, uses the same 329-block memory pool as Spread. The new rule can spend additional free blocks on up to four checkpoints in the active file. We tested it on six new logs with fixed changes at 25%, 50% and 75% of eligible lines. Each method ran first once.

| Policy | Edit hits | Six edits | All 18 requests | Elapsed | GPU board |
|---|---:|---:|---:|---:|---:|
| Spread | 4/6 | 121.57 s | 263.64 s | 364.45 s | 12.77 Wh |
| During | **6/6** | **99.35 s** | **241.49 s** | **345.41 s** | **11.83 Wh** |

**Two visits explain the saving.** On the largest logs, the server could now reuse 33,984 tokens after the three-quarter edit and 20,160 after the halfway edit. The requests took 19.42 and 26.14 seconds, down from 33.85 and 33.83. Reuse was identical on the other 16 visits. All 18 pairs returned identical, correct answers. The first set took 5.74 seconds longer including cooling and the second saved 24.78 seconds. Overall this saved 18% of edit time, 8% of request time and 5% of elapsed time. It leaves the cost of a first read effectively unchanged.

The largest file always came last, so size and position remain confounded. This is a targeted follow-up to the misses above. [Compare the visits](explorer.html#during) · [Active states](active_states.py) · [Paired results](tables/file-rotation/during_pairs.csv) · [Which states survived](tables/file-rotation/during_coverage.csv) · [Protocol](PROTOCOL.md#refreshing-checkpoints-during-prefill)

**In the terminal with late changes**, the experimental `projects-during.zip` returned the right tickets nine times and reused a prefix on every return. Six return visits took [21.50 seconds](tables/file-rotation/terminal_during.csv) and all commands plus checks took 113.10 seconds. Tail took 11.13 seconds on its six returns. These runs used different workers. When changes are likely to be near the end, Tail remains the default. Use the additional mode to test changes at less predictable locations.

</details>

<details>
<summary>Python snapshots, writing, transcription and attention memory</summary>

## What happens in a Python project?

Each snapshot contains Python source files from this repository. Three questions ask for actual default arguments. For each one we read the value, change it, then restore it. We keep the server running through all nine requests. The question always refers to the same file and function within a triplet.

| Files | Initial input | Late change | Middle change | Early change | Three undos | Original total | Focus total |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 29 | 32,948 | 1.54 s | 7.86 s | 13.81 s | 0.29 s | 58.98 s | 37.80 s |
| 33 | 48,713 | 1.62 s | 13.12 s | 22.04 s | 0.22 s | 97.30 s | 60.12 s |
| 53 | 64,682 | 2.90 s | 19.47 s | 32.85 s | 0.33 s | 142.41 s | 89.02 s |

Change times measure first visible text in Focus. Undo and total columns include the replies. The total covers first reads too. On the largest snapshot, the first tuned configuration spent 53.17 seconds just restoring the originals. Focus kept the previous versions available. **The same 27 correct answers took 37.4% less time overall**, falling from 298.68 to 186.94 seconds compared with the original service. This is a test of locating arguments in these snapshots. It does not measure how quickly the model can solve a programming issue. [All requests](tables/overview/source.csv) · [Profile totals](tables/overview/files.csv) · [File order](layouts.json)

## Writing and copying

| Input | Writing, original | Writing, tuned | Copying, original | Copying, tuned |
|---:|---:|---:|---:|---:|
| 32,768 | 144.5 | 161.9 | 273.4 | 305.3 |
| 49,152 | 123.5 | 148.9 | 234.9 | 276.2 |
| 65,536 | 116.7 | 129.2 | 205.8 | 253.7 |

Values are **streamed tokens per second**. For each length, writing pools three samples at temperature 0.7 and copying pools two exact transcriptions of the same 123-token answer. Eight of nine writing samples on each service hit the 320-token limit. The transcription adds 137 input tokens to the first prompt. Neither measure estimates time to a correct finished solution.

* [tail.py](tail.py) computes only the last sixteen attention output rows for eligible large, single-request prefill calls in the one-layer drafter. The cache update still writes every position. Only the last rows can reach the sampler. Three GPU checks matched the corresponding output rows exactly, and all 30 replies matched Dense in the isolated test.
* [wide.py](wide.py) uses more parallel segments for five to nine verification queries when there is enough scratch space. The target reads every position. At 65K, one nine-query call fell from 3.27 to 1.28 ms. The reduction order changes. See [all kernel comparisons](tables/attention/kernels.csv).
* [pages.py](pages.py) keeps the first page and recent pages in short **draft** reads. The full-attention layers of the target still see the whole prompt. Using just a sliding window helped copying but hurt writing. See [Windowed-MTP](https://arxiv.org/abs/2607.21535), [StreamingLLM](https://arxiv.org/abs/2309.17453) and the [page checks](data/wide/pages.check).
* The [width sweep](tables/overview/widths.csv) favors three drafts for three writing samples at 65K, and seven for a repeated passage. Seven drafts and one target query fit into one tile. Four remains the ordinary chat setting. The 346 tokens/s transcription with seven proposals is specific to a passage already in the input.

Sprint scores the vocabulary approximately and recomputes the leading 64 scores with the original weights. Every proposed token went through verification against that target. There is no guarantee of identical answers after changing GPU arithmetic or proposals. On a short 30-question audit at two seeds, the earlier BF16 service and the tuned configuration passed exactly the same 37 of 60 attempts. Five replies differed. [How the target changes](../projection/README.md)

### Did the writing result carry over?

We reserved different log contents, six new instructions and two temperatures for a second test on the original and tuned services. Each instruction ran once at each temperature and size. These are pooled streaming rates on the six pairs in each cell.

| Input before the writing request | Greedy, original → tuned | Temperature 0.7, original → tuned | Pairs with faster streaming |
|---:|---:|---:|---:|
| 33,349 | 149.9 → 168.1 | 143.2 → 164.8 | 12 of 12 |
| 48,925 | 133.8 → 149.9 | 130.7 → 153.4 | 11 of 12 |
| 65,319 | 112.5 → 138.1 | 113.1 → 142.3 | 12 of 12 |

Across all 36 pairs the rate rose from **129.5 to 152.3 tokens/s**. Including the initial wait for each writing response, the total fell from 111.51 to 93.87 seconds. Both services got all nine lookup questions right. They produced identical text in just two writing pairs. The generated totals were 13,220 and 12,882 tokens, and both hit the cap on 14 responses. We did not grade the open-ended answers. [Confirmation data](tables/overview/confirm.csv) · [Instructions](confirm.py)

The later BF16 service, Split, also streamed faster than the original on 35 of 36 prompts. Its pooled rates at 33,349, 48,925 and 65,319 initial tokens were **165.6, 151.7 and 136.4 tokens/s**, up from 146.5, 132.3 and 112.8. Total time for the 36 replies fell from 111.51 to 93.08 seconds. Only three replies matched the original text exactly. Both configurations stopped naturally on 22 requests and reached the 512-token cap on 14. [Compare rates by temperature](tables/overview/writing_rates.csv)

Applying the page-copy change alone to Split preserved every reply and left the pooled rate at **150.5 tokens/s**. Median first text fell from 153 to 82 ms. The 36 writing replies took 91.08 seconds. This is the `copies` run. The timing difference appears before sustained streaming.

### When does an 8-bit cache help?

The INT8 variant keeps the AWQ weights and a 131,072-token request limit. It changes the storage of each key and value, the page length, the attention kernels and the pages seen by the draft model. The GPU pool grew from [147,644 to 239,852 tokens](tables/hardware/capacity.csv). With two 65K logs and a third 32K log in the [rotation](tables/file-rotation/rotation.csv), the 8-bit service reused a prefix on **all five returns**. BF16 needed two fresh reads. The eight replies took 82.55 seconds on INT8 and 128.83 seconds on Split. This comparison uses the earlier copy routine on both services. Both servers answered all eight questions correctly.

We measured writing on the same 36 prompts as before. These measurements are for Split and INT8, before changing the copy routine. Each row covers six prompts with two temperatures.

| Initial input | BF16 tok/s | INT8 tok/s | BF16 total | INT8 total |
|---:|---:|---:|---:|---:|
| 33,349 | 165.6 | 181.0 | 29.60 s | 31.02 s |
| 48,925 | 151.7 | 164.2 | 30.51 s | 28.26 s |
| 65,319 | 136.4 | 153.9 | 32.98 s | 31.94 s |

INT8 streamed faster on 34 of 36 prompts. It also produced 377 more tokens. First text took a median 229 ms compared with 153 ms on Split. The pooled rate rose 10.2% and the time to complete all 36 replies fell 2.0%. Just two writing replies matched between services. We did not score their quality. Both caches gave 27 correct, identical answers on the [Python file lookups](tables/overview/files.csv). [Writing rates](tables/overview/writing_rates.csv) · [Kernel measurements](tables/attention/cache_reads.csv) · [Layout checks](tables/attention/precision.csv)

On the earlier `copies` and `copies8` services with the revised page copy, before indexing, these same 36 writing tasks took **91.08 seconds** on BF16 and **87.19 seconds** on INT8. Streaming rates averaged 150.5 and 166.0 tokens/s. The original Note 5 service took 111.51 seconds. INT8 still took about one second more than BF16 for the 12 replies in the smallest band. Their median wait for first text was 328 ms on INT8. Look at [all three bands](tables/overview/writing_rates.csv) before picking the larger cache for one file.

**Python edits were harder.** We gave each of 24 functions to the model three times, once with each archive. Ignoring one enclosing Markdown fence, Split matched the expected code on 16, 16 and 16 functions. INT8 matched 15, 15 and 16. On the 46 cases both matched, the 8-bit service took 69.50 seconds compared with 72.75 seconds on Split. A name and syntax check would have admitted 19 mismatches on Split and 21 on INT8. Some differences may be functionally equivalent. We never executed the outputs. [All edit scores](tables/function-edits/practice.csv)

### How many tokens should Qwen propose?

We repeated the 36 writing tasks twice, reversing each pair on the second pass. The first version put four proposals first on every new instruction, which sometimes meant processing an additional 512 input tokens. The two passes balance that cost. At the usual temperature of 0.7, three and four proposals delivered **153.3 and 153.0 tokens/s**. Three saved 5.59 seconds, while producing 808 fewer tokens. With greedy decoding, three proposals gave a slightly higher streaming rate but took 0.83 seconds longer overall. The client keeps four for chat.

On 48 two-message code edits, six and seven proposals took 75.28 and 75.62 seconds. Seven had one extra exact answer. The 30 tasks that produced identical correct code at every setting took 44.92 and 45.00 seconds. Eight proposals took 51.29 seconds on those same tasks. The client keeps six for edits. [Case counts, lengths, cache hits and timings](tables/function-edits/choice.csv)

A higher transcription rate can still finish later. With INT8 and the revised page copy, seven proposals streamed the 123-token passage at 384.6 tokens/s versus 286.2 for four proposals. Yet the seven-proposal request took 546 ms in all, compared with 475 ms. Four proposals ran later and the request reused an extra 192 tokens. This [sweep](tables/overview/widths.csv) mixes proposal count with the state of the cache. We therefore repeated the comparison after warming the same passage at both widths.

In the [repeat test](tables/overview/recopy.csv), the two requests reused the same prefix and produced the exact same 123-token passage in each of 36 pairs. Seven proposals finished sooner in every pair. This result is specific to exact transcription. These times include waiting for the first text.

| Cache | First input band | Four proposals | Seven proposals | Median paired saving |
|---|---:|---:|---:|---:|
| BF16 | 32K | 448 ms | 345 ms | 103 ms |
| BF16 | 49K | 503 ms | 386 ms | 118 ms |
| BF16 | 65K | 553 ms | 421 ms | 133 ms |
| INT8 | 32K | 425 ms | 334 ms | 94 ms |
| INT8 | 49K | 470 ms | 367 ms | 103 ms |
| INT8 | 65K | 512 ms | 397 ms | 115 ms |

### Which part of the first read is worth changing?

We tried decompressing each layer's matrix before a dense multiplication. The conversion cost erased most of the benefit. In full attention, gathering one layer's keys and values into a **256 MiB** temporary buffer paid for the copy on all six shapes we tried. A 4,032-query call over 65,536 positions took 179.27 ms with the gather and 188.85 ms on the original paged layout. On five more checks with shuffled pages the live KV data and attention outputs matched exactly. The extra workspace is shared across layers. [All component timings](tables/attention/components.csv) · [Live implementation](staged.py) · [Numerical checks](data/packed/pack.check)

We then gave five kernels or data layouts identical, already gathered BF16 tensors. With 4,032 queries at 65,536 tokens, the current path took 177.10 ms per layer. The best alternative took 175.29 ms. This 1.0% difference applies only to one part of prefill and excludes any new packing cost. We kept the original implementation.

| Keys | Queries | vLLM | vLLM, heads first | FlashInfer | FlashInfer, heads first | cuDNN, heads first |
|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | 4,032 | 86.25 | 85.17 | 84.57 | 84.25 | 88.29 |
| 48,925 | 2,304 | 76.18 | 76.31 | 75.77 | 75.67 | 81.09 |
| 65,536 | 4,032 | 177.10 | 175.29 | 176.09 | 175.36 | 182.75 |

Values are median milliseconds over nine shuffled rounds. Reordering keys and values on the vLLM path preserved the exact output for all six shapes. The other implementations differed slightly. [All 30 combinations](tables/attention/dense_attention.csv) · [Method](dense_trial.py)

#### How much space does attention actually need?

**Half of the temporary buffer was enough.** On six attention shapes, [processing two heads at a time](head_prefill.py) halved the 256 MiB workspace and gave bit-for-bit identical outputs. At 65,536 live positions and 4,032 queries, one layer took 177.29 ms with four heads and 175.82 ms with two. The worst median cost for two heads was 3.93% across the six shapes. One head needed just 64 MiB but was 19.66% slower on a shorter query. Each head still sees the full context.

**On the full server the saving was 114 MiB.** With the same 90% allocation, peak usage went from 11,495 to 11,381 MiB. All [48 replies and token reuse counts](tables/project-switching/head_pairs.csv) matched, including 20 incorrect answers. The server still reported room for 144,844 tokens. Complete commands took 167.94 and 166.99 seconds. Including checks, elapsed time rose from 224.29 to 319.58 seconds because the second run paused twice for 120.07 seconds while other jobs were active. The [two clocks](tables/hardware/session_power.csv) answer different questions. A sub-second difference across these commands is too small to claim a speedup here.

[All six shapes](tables/attention/head_prefill.csv) · [Command totals](tables/project-switching/head_summary.csv) · [Measurement protocol](PROTOCOL.md#how-many-heads-need-a-workspace-at-once)

#### Does skipping the last two draft operations on unused rows help?

**Yes, by about a third of a second on a fresh read.** The single draft layer only needs the end of the prompt to start generating. We already shortened the attention calculation. We now limited the output projection and feed-forward network after it to the last 16 rows of each eligible chunk. The target still read every token, and the draft layer still wrote every key and value.

| Input | Full, four opens | Last 16, four opens | Median saving per open | Faster |
|---:|---:|---:|---:|---:|
| 32K | 54.67 s | 53.49 s | 207 ms | 4/4 |
| 49K | 90.31 s | 89.14 s | 287 ms | 4/4 |
| 65K | 132.62 s | 131.06 s | 382 ms | 4/4 |

On the same BF16 worker we balanced which mode ran first and opened each attachment in two fresh cache groups. Across the twelve pairs time to first visible text fell from 277.60 to 273.69 seconds (**1.41%**). Both modes answered all 12 first questions and all 12 follow-ups correctly, with identical replies. The follow-ups took 1.020 and 1.028 seconds to first text in total. They needed none of the shortened operations.

The [worker records](tables/attention/row_counts.csv) account for 156 eligible chunks per measured arm. Each of the two operations processed 589,824 rows in full and 2,496 with the change. Outputs in an initial audit differed slightly because a smaller matrix can change rounding. This is a research worker. The scope is one dense prediction layer on one stream. [Compare every pair](tables/attention/row_pairs.csv) · [Totals](tables/attention/row_savings.csv) · [Method](PROTOCOL.md#do-unused-draft-outputs-matter-during-prefill) · [Code](last_rows.py)

### Why 65 new tokens can cost twice as much as 64

A follow-up can reuse almost the entire prompt and still spend time attending to it. At a 65,536-token total length, processing 64 new query positions took **5.24 ms** per attention layer. At 65 it took **10.38 ms**. We tested a single split-KV launch that distributes the existing keys across 16 groups, then combines their partial results. It uses 32.25 MiB of temporary GPU memory and reads every key. We hold the launch settings fixed across lengths.

| New query positions | Paged attention at 65K | Split-KV at 65K |
|---:|---:|---:|
| 16 | 5.22 ms | 1.42 ms |
| 32 | 5.21 ms | 2.37 ms |
| 42 | 5.23 ms | 3.31 ms |
| 64 | 5.24 ms | 4.71 ms |
| 65 | 10.38 ms | 5.64 ms |
| 88 | 10.39 ms | 6.61 ms |
| 128 | 10.42 ms | 8.95 ms |

These medians cover a single GPU operation. The split was slower on several shapes with only 1,536 tokens of context. We restricted the new path to 10–128 query positions on a single input with a reported length of 16,384–67,584 tokens. Across 85 further checks the largest relative difference in the output norm was 0.00314 or less. Rounding can affect generation. A separate sweep of the verification kernels found at most a 0.02% saving across the three long inputs at the ordinary query widths of 3, 4, 5, 7 and 8. [Follow-up sweeps](tables/attention/short_queries.csv) · [Checks on padded inputs](tables/attention/follow_checks.csv) · [Verification sweeps](tables/attention/launches.csv)

</details>

<details>
<summary>Function edits, source drafts and completion prefixes</summary>

## Attaching a Python project to an edit

The 53-file snapshot includes old examples of code tasks. In the original client, Qwen saw one long user message ending in the target function and the instruction. It often rewrote an unrelated function. At four, six and eight drafts the original and tuned servers both scored **zero strict successes in 24 tasks** at each count. Removing a single Markdown fence gave one match per setting. A separate seven-draft pass on the tuned server yielded the same scores. All runs kept the original instruction to emit a bare function. [Every draft count](tables/function-edits/patches.csv)

We tested a change that keeps exactly the same text. End the first user message after the reference files and put the target function plus the instruction in a second user message. Both messages remain at user privilege. Qwen's template added exactly four input tokens in each of 72 pairs.

| Task set | First function name matched, one → two | Exact response, one → two | Exact code, one → two | Seconds, one → two |
|---|---:|---:|---:|---:|
| Initial set at 65K | 6 → 23 | 0 → 0 | 1 → 13 | 51.92 → 45.12 |
| Additional set at 32K | 13 → 23 | 0 → 1 | 5 → 15 | 35.87 → 32.50 |
| Same additional set at 65K | 7 → 22 | 0 → 0 | 4 → 16 | 48.09 → 41.22 |

Each accuracy count covers all 24 functions. Exact code permits stripping one complete enclosing Python or unlabelled Markdown fence, with no other changes beyond trimming outer whitespace. The original pass and the two-message pass on the initial set used different cache histories. The first six cases informed our prompt choice. The two additional runs alternated order within a case and reversed it across sizes. Their time columns exclude the first two pairs, removing the initial file load and keeping 11 pairs in each order. This timing exclusion was chosen after seeing the first load. [Per-function pairs](tables/function-edits/edit_pairs.csv) · [Totals](tables/function-edits/edit_summary.csv) · [Individual layouts](tables/function-edits/boundary.csv)

**Confidence in the effect.** The additional set has 24 distinct functions evaluated twice. Among its 48 comparisons, 23 went from a code mismatch to a match and one went the other way. Resampling whole functions together across lengths gave a central 95% range of +27 to +65 percentage points for code accuracy. The observed time saving was 12.2% on the warm pairs. Its corresponding range was −16.6% to +32.2%, so the trial leaves the direction of the speed effect uncertain. The data cover edits to these functions in two specific archives. [Resampling results](tables/function-edits/paired.csv) · [Method](paired.py)

The Focus client separates user messages only for `--edit` with `--context`. Ordinary answers still stream. The optional `--bare-function` filter waits for completion and accepts one parseable Python function bearing the input name. In the additional 65K trial it would emit 22 answers, of which 16 matched the requested code. This is a formatting check. Review changes before using them. None of the comparisons ran generated code.

A separate test used ordinary factual questions. We inserted tickets throughout [four new logs](recall.py) and asked for them one at a time. Both layouts got [64 of 64 follow-ups](tables/file-chats/recall.csv) right. The 64 replies took 19.33 seconds using one user message and 19.37 using two. The app keeps the one-message layout for these questions.

### Can the worker draft from the original function?

Small edits often keep most of a function. We let the worker look for the last few tokens in the current prompt and suggest what followed. The target still checks each proposal. We kept the first step of the neural draft model (MTP) so that it sees the verified history and can take over at any time.

We attached each of three Python archives and gave the worker 24 separate functions to change. The experiment pairs the same prompt, archive, greedy decoding and six proposals per step. Each method has its own warmed copy of the file. The clock includes waiting for the first text and generating the whole reply. [Design and counters](PROTOCOL.md#verified-source-proposals) · [Explore paired answers](explorer.html#drafts) · [Results](tables/source-drafts/proposal_summary.csv)

| Archive | Edits | Neural | From the prompt | Faster edits | Same reply | Exact edits each |
|---|---:|---:|---:|---:|---:|---:|
| 32K | 24 | 33.60 s | 24.19 s | 23 | 24 | 16 |
| 49K | 24 | 43.46 s | 38.16 s | 23 | 24 | 16 |
| 65K | 24 | 41.58 s | 31.27 s | 23 | 24 | 16 |
| All | 72 | **118.64 s** | **93.63 s** | 69 | 72 | 48 |

Source proposals saved **21.1%** in total. The central 95% interval runs from 3.7 to 30.7% when resampling the 24 functions with their three sizes together. The worker reused the same number of input tokens in every pair. Both methods produced 21,135 tokens in total and the same text and finish reason on all 72 edits. Median first text took 256 ms with neural drafting and 262 ms with lookup. The savings came during generation. These are repeated edits with most of the output already present in the prompt. They say little about writing new code.

We stripped at most one outer Markdown fence before comparing each function with the requested edit. Of 24 misses, 19 would have passed the client's name and syntax checks. Review the diff even if the client prints a function. The comparison did not execute any generated code.

#### When matching the prompt stops working

On `06-encode` at 49K the model wrote a long assertion. Both runs hit the 768-token limit with the same wrong answer. Source drafting needed 591 rounds of verification and took 9.86 seconds. Neural drafting took 124 rounds and 2.59 seconds. The other two sizes did not show the same delay.

We added a fallback. Start with seven proposals from the prompt. If the last twelve advances together produced at most 24 output tokens, switch to six neural proposals for the rest of the answer. The scheduler already sees these counts. On the troublesome request, the worker tried 14 lookups and switched. The reply took 2.68 seconds and was still wrong. This changes both the starting width and the switch rule. We used this example to design the rule.

The [full comparison](tables/source-drafts/proposal_pairs.csv) switched on 12 of 72 edits. All 72 replies and prefix lengths still matched the neural baseline. Lookup with the fallback won 66 pairs and cut the total from **118.61 to 85.71 seconds** (27.7%, resampling interval 22.1 to 32.7%). At 49K, where the long failure occurred, 24 edits took 30.54 seconds versus 43.40. The [worker counters](tables/source-drafts/fallback.csv) separate the two kinds of proposal. Streaming reached 325 tokens/s in aggregate across the serial responses. The median time to first text stayed near 260 ms.

**One mistake drives most of the extra saving.** The fixed six and seven with fallback settings produced identical replies and prefix lengths across [all 72 source pairs](tables/source-drafts/draft_changes.csv). Of the 7.92 seconds saved between launches, `06-encode` at 49K accounts for 7.17. On the 48 correct edits, the second setting won 42 times but took 50.02 seconds overall versus 49.48. In particular, `12-mapped` switched at all three lengths and took 124 to 126 verification rounds to return the same 494 tokens that took 100 rounds using six proposals. The neural controls differed by 0.03 seconds over all 72 edits. Both source settings saved time compared with their own neural controls.

#### Can a token we already computed help?

The neural drafter runs once per group to keep its cache current. Its first prediction was being discarded. We used that prediction to choose between weak matches in the prompt. Strong matches still win on their own. This change adds no model call. The greedy target still checks each proposed token.

Across the same 72 edits, **verification rounds fell from 3,786 to 3,712**. There were fewer rounds on 69 edits and the same number on three. Rounds accepting no proposal fell from 873 to 725. Every reply, finish reason, output token count and prefix length matched between the two source runs. The 48 exact edits alone took 50.02 versus 49.19 seconds.

| Seven proposals with fallback | MTP seconds | Source seconds | Source rounds | Exact per method |
|---|---:|---:|---:|---:|
| Original | 118.61 | 85.71 | 3,786 | 48/72 |
| First prediction on weak matches | 118.62 | **84.46** | 3,712 | 48/72 |

The additional saving over the previous source run is **1.46%**. These are separate launches. The two neural control totals differed by 0.02 seconds. Both source runs switched to neural drafting on twelve edits. Including six initial loads, warmup questions, both methods, sampled checks and the intervals between measured requests, the new 162-request run took 399 seconds. [Inspect paired replies](explorer.html#drafts) · [Compare rounds](tables/source-drafts/draft_changes.csv) · [Read the rule](weak_match.py)

#### What happens with thirteen proposals?

We increased the worker’s maximum from eight to thirteen. It could start each edit with thirteen tokens copied from the prompt, still switching to six neural proposals after a sustained run of short advances. We kept a six-token neural control on that worker. Both settings had less memory available to keep files. The [reported capacity](data/cache_size.json) fell from 147,644 to 139,145 tokens. This is an estimate, and the attention code changed too.

At 32K and 49K, [48 edit pairs](tables/source-drafts/proposal_pairs.csv) took 77.20 seconds with the neural control and 50.19 seconds with the wider source method. Both produced 32 exact edits with matching cache hit lengths. One correct edit was lost, one gained and a third reply changed while remaining wrong.

At 65K, the wider worker streamed quickly once it got going. It also had to read the entire file again fourteen times. Each full reload delayed first text by about 33 seconds. All 24 paired replies still matched on that worker. Three pairs needed a reload on both methods.

| Worker at 65K | Neural reloads | Source reloads | Source rounds | Neural seconds | Source seconds |
|---|---:|---:|---:|---:|---:|
| Seven with fallback | 0 | 0 | 1,207 | 41.59 | 30.97 |
| Thirteen with fallback | 8 | 6 | 899 | 301.55 | 223.81 |

**The wider source setting took over seven times as long at 65K despite doing fewer verification rounds.** Across the whole 72-edit experiment the thirteen-token method took 274.00 seconds versus 378.75 for its own control. The corresponding resampling interval for the saving spans a 25.6% slowdown to a 61.7% improvement. The worker, memory reservation and kernels changed together between launches. We kept seven with fallback for the file editor. [Check every full reload](explorer.html#drafts) · [Request and round totals](tables/source-drafts/proposal_summary.csv)

#### Keeping both paths while checking thirteen proposals

**Refreshing two cached file paths removed every reload in the repeat.** The GPU held the same 139,145-token estimated pool. Before the change, the first missing page on a return could make the entire attachment unreadable from cache. We refreshed the existing attention pages leading to each file boundary along with the recurrent state at that boundary. The pages stayed eligible for eviction. Both methods used this rule.

| Archive | Warm pairs | MTP | Source | Same reply | Exact MTP | Exact source |
|---:|---:|---:|---:|---:|---:|---:|
| 32K | 24 | 33.71 s | 22.02 s | 23 | 16 | 15 |
| 49K | 24 | 43.52 s | 28.19 s | 22 | 16 | 17 |
| 65K | 24 | 41.67 s | 28.89 s | 24 | 16 | 16 |
| All | 72 | **118.90 s** | **79.10 s** | 69 | 48 | 48 |

At 65K each of the 48 edit requests reused 64,576 tokens. The worker [refreshed 232 blocks](tables/source-drafts/draft_files.csv) after each. In the previous wider run eight neural requests and six source requests reloaded. All 144 replies and output lengths matched their respective earlier runs. Comparing source and neural within the repeat gives **33.5% less time** (26.3–39.4% resampling functions). Only the 65K band preserved every answer between methods. Median first text stayed near 325 ms there.

The comparison with the seven-token fallback is smaller. On [69 source replies with matching text, token count and reuse](tables/source-drafts/draft_changes.csv) across the two launches, time fell from 81.51 to 74.79 seconds. On the 47 matching correct replies it fell from 49.15 to 44.57 seconds. Those are selected subsets. The whole 162-request wider run, including six first reads, warmup questions, sampled controls and cooling intervals, took 487 seconds. The earlier wider run took 1,134. Cooling accounted for 135 and 293 seconds respectively. [View the comparison](explorer.html#drafts) · [Inspect elapsed time](tables/hardware/elapsed.csv) · [Use the optional client](FAST.md)

#### Is the faster 8-bit cache worth using for edits?

With thirteen proposals the INT8 cache gave the lowest total on the 72 edits, **75.54 seconds**. The BF16 worker took 79.10 seconds and returned two more exact functions. All four workers reused the archive on every edit. These are separate launches. The thirteen-proposal BF16 run also refreshed both paths. The larger INT8 pool did not need that rule for this test.

| Cache and proposals | Neural seconds | Source seconds | Source wins | Same reply within worker | Exact on each route |
|---|---:|---:|---:|---:|---:|
| BF16, seven | 118.61 | 85.71 | 66 | 72 | 48 |
| INT8, seven | 110.46 | 79.73 | 65 | 72 | 46 |
| BF16, thirteen with path refresh | 118.90 | 79.10 | 64 | 69 | 48 |
| INT8, thirteen | 110.66 | 75.54 | 64 | 71 | 46 |

For thirteen source proposals the [69 pairs with matching replies, finish reasons, lengths and reuse](tables/source-drafts/draft_changes.csv) took 72.82 seconds in BF16 and 69.79 in INT8. INT8 won 68 of them. All three different replies occurred at 49K. Functions 03 and 12 lost exact matches. Function 06 ran out of tokens on both workers. At 65K every source reply matched across the two workers and the 24 edits took 28.89 and 27.61 seconds. That does not establish equal quality on other files.

The [first INT8 attempt with thirteen proposals](data/byte13-cut/sensors.csv) stopped on a host temperature limit after loading two files. A fresh launch completed all 162 requests. We [temporarily limited CPU time for concurrent builds](PROTOCOL.md) during part of the measurements and restored the limits. These timings exclude startup, the file loads and any waits before submission. [Compare cache choices](tables/source-drafts/proposal_summary.csv) · [Check the shared host](tables/hardware/shared_host.csv)

#### Does that carry over to new edits in the terminal?

Yes for the timed commands in this test. We held out twelve other functions from our analysis and driver code. For each, we specified a substitution and used the same command with and without `--source-drafts`. Both methods read an attached archive populated in a separate cache namespace. We balanced command order and the assignment of the two cache groups. All 36 pairs reused identical numbers of prompt tokens and produced the same replies and finish reasons. [Task definitions](edit_cases.py) · [All commands](tables/source-drafts/terminal_edits.csv) · [Timing summary](tables/source-drafts/terminal_edit_summary.csv) · [Try the example](SOURCE-EDITS.md)

| File | Twelve neural commands | Twelve with lookup | Faster with lookup | Switched | Exact edits each |
|---|---:|---:|---:|---:|---:|
| 32K | 14.30 s | 10.45 s | 10 | 1 | 7 |
| 49K | 18.68 s | 13.59 s | 11 | 1 | 8 |
| 65K | 19.81 s | 15.76 s | 10 | 2 | 7 |
| All | **52.80 s** | **39.79 s** | 31 | 4 | 22 |

The clock runs from Python process launch to exit, including reading the file. Total command time fell by **24.6%** (17.4 to 31.4% when resampling the twelve functions). Median first text reported by the client hardly moved, from 263 to 264 ms. Both methods generated 9,929 tokens. The 22 correct pairs took 30.97 and 20.99 seconds. Among the other 14, seven would have passed a structural filter on each path. The worker switched to neural drafting on four edits, all wrong.

The first three file reads took another 69.76 and 69.22 seconds. With those loads, command time fell from 122.56 to 109.02 seconds. The benchmark also checked for other workloads and waited for the machine to cool **before** some commands. These pauses follow work done by either method. Charging them to whichever method happened to go next gives 137.38 and 167.38 seconds including loads. A single interleaved trial cannot tell us how much time someone running one method throughout would save.

#### How fast is the two-file editor in a terminal?

[Focus Fast](FAST.md) reserves thirteen proposals, refreshes both file paths and offers a choice of lookup rules. We repeated the twelve terminal tasks at three sizes on this worker. With `--source-drafts --drafts 13`, the same 22 edits were exactly right as with neural drafting, and the command finished sooner in 31 of the 36 pairs.

| File | Twelve neural commands | Twelve with 13 proposals | Same reply | Same reuse | Exact per method |
|---|---:|---:|---:|---:|---:|
| 32K | 14.48 s | 9.49 s | 12 | 12 | 7 |
| 49K | 18.81 s | 12.50 s | 11 | 12 | 8 |
| 65K | 20.28 s | 15.26 s | 12 | 4 | 7 |
| All | **53.57 s** | **37.25 s** | 35 | 28 | 22 |

This saved **30.5%** of warm command time. The central 95% interval from resampling the twelve functions was 20.7–39.5%. Median time to first text changed little, from 272.5 to 270.5 ms. On the 22 jointly correct commands, time fell from 31.46 to 18.86 seconds. Seven wrong edits still passed the name and syntax checks per method.

The one changed reply at 49K contained invented constants under both settings. At 65K, five source requests reused 64 fewer tokens than the control and three reused 64 more. No warm command reloaded the whole file. Restricting the comparison to 27 pairs with the same reply, finish reason, output count and prefix hit leaves **39.31 versus 26.97 seconds**. This is a descriptive subset of the full comparison.

Loading all three archives took 69.73 and 69.44 seconds, bringing per-method totals to 123.31 and 106.69 seconds. Running both methods took 352.15 seconds including 52.73 seconds of cooling, 67.04 seconds of waits for a busy CPU and other checks. CI jobs ran throughout. We temporarily limited two jobs, then verified their previous limits were restored. We cannot assign shared pauses fairly to either method.

**With the default seven proposals** the 36 warm commands fell from 53.48 to 39.82 seconds, a saving of 25.6% (18.9–31.9%). All 36 replies and finish reasons were identical to the neural control. Exact matches were the same 22. The first three opens added 70.83 and 73.90 seconds. Both methods together took 322.71 seconds including checks and pauses. This run overlapped CI too. It spent 21.01 seconds waiting for the host CPU.

[Directly comparing the two launches](tables/source-drafts/terminal_widths.csv), 35 source commands had identical replies, finish reasons, output lengths and prefix hits. Thirteen proposals won 29 of these, taking 34.57 seconds versus 37.42 with seven. The neural controls matched on all 36 and differed by 0.09 seconds in total. The two source settings change both the match ranking and the width. Concurrent jobs and waits also differed. Neither setting guarantees identical answers on other inputs.

[All command pairs](tables/source-drafts/fast_terminal.csv) · [Timing and exactness](tables/source-drafts/fast_terminal_summary.csv) · [Opens and checks](tables/source-drafts/fast_terminal_totals.csv) · [Concurrent jobs](tables/hardware/shared_host.csv)

#### How much time did four complete sessions take?

We repeated the commands on four freshly started servers. Each session used just one method throughout. We reversed the order of methods, files and functions in the second comparison. Every session opened three archives and made 36 edits. The same 22 were correct. All 78 pairs of commands, including the file loads, had matching text, finish reason and prefix lengths.

| File order | Method | Open files | Edits | Checks | Elapsed | GPU energy |
|---|---|---:|---:|---:|---:|---:|
| 32K first | Neural | 69.64 s | 52.89 s | 22.14 s | 144.69 s | 5.42 Wh |
| 32K first | Lookup and fallback | 69.57 s | 39.83 s | 13.86 s | **123.28 s** | 4.78 Wh |
| 65K first | Lookup and fallback | 69.59 s | 39.84 s | 21.13 s | **130.58 s** | 4.85 Wh |
| 65K first | Neural | 69.63 s | 52.86 s | 23.21 s | 145.71 s | 5.44 Wh |

Across both orders, the edits took **24.7% less time** and the complete sessions took **12.6% less time**. Estimated GPU board energy fell from 10.87 to 9.63 Wh. About 26 seconds of the 36.54-second difference came from the edits themselves. Most of the rest came from variation in cooling delays. The edits finished sooner in 32 of 36 pairs in one order and 30 of 36 in the other. The same functions repeat across orders. File reads still cost about 70 seconds per session. An occasional edit with a fresh attachment will see a much smaller gain.

[Compare clocks](explorer.html#edit-sessions) · [Session totals](tables/source-drafts/edit_sessions.csv) · [Individual commands](tables/source-drafts/session_commands.csv) · [Protocol and order](PROTOCOL.md#measuring-a-session-with-one-drafting-method)

#### Did keeping just the file boundary help edits?

[Every command](tables/file-chats/file_pairs.csv) · [Totals](tables/file-chats/file_priority.csv) · [What the worker checked](protect_file.py)

We alternated two sessions per file. Each copied, edited and revised four functions. We repeated the 65K sequence after reversing the order and switching the functions between sessions. This test changed priority only for the entries at the file boundary after a hit. It left the earlier attention pages and the other session alone.

At 65K the ordinary policy lost a recurrent entry at token 64,576 on 20 of 24 requests, then 17 of 24 on the repeat. Priority prevented all **37** losses. It saved **zero input tokens**. In every case the ordinary lookup had already matched 64,640 positions. Both policies could start 64 tokens beyond the checkpoint we tried to preserve.

| Command measure across all sizes and the repeat | Usual | Boundary priority |
|---|---:|---:|
| Complete reloads after the openings | 0/96 | 0/96 |
| New input tokens after opening | 25,051 | 25,051 |
| Correct after opening | 57/96 | 57/96 |
| Commands after opening | 81.63 s | 81.65 s |
| Including the eight opening commands | 286.06 s | 285.88 s |
| Including checks and cooling | 376.80 s | 384.88 s |

All 96 replies and cached lengths after opening matched. To judge an eviction rule, check how much work the next lookup actually saved.

### Where should a Python completion start?

[Inspect each edit](explorer.html#function-start) · [Compare the first tokens](explorer.html#one-token) · [Read Note 7](../pdf/07-python-completions.pdf) · [Run Focus Name](START-NAME.md)

Asking Qwen to return an edited function can produce prose or a fenced answer. The client can fill in the beginning of the answer with the existing function name. How much should it supply? A [six-way pilot](explorer.html#punctuation) on twelve functions favoured stopping just before the parenthesis. We tested both stopping points on another 24 functions, each with three attached project sizes.

| Beginning of the answer | Exact text | Same parsed tree | Inexact suggestions that pass the filter |
|---|---:|---:|---:|
| Qwen starts | 29/72 | 29 | 16 |
| Client supplies `def name(` | 0/72 | 32 | 66 |
| Client supplies `def name` | **43/72** | 45 | 29 |

Both comparisons had their own free-start control. The two control runs returned identical replies. Giving just the name gained 14 matches on 11 functions and lost none. The [95% interval](tables/completions/opening_intervals.csv) for the change was +9.7 to +29.2 percentage points, resampling whole functions. The [72 commands](tables/completions/opening_summary.csv) cost 67.05 seconds for the free start and 67.93 with the name. Time spent per exact suggestion fell from 2.31 to 1.58 seconds across this batch. That calculation assumes an independent check can identify a match for free. The syntax check alone would also let through **every remaining miss**.

**What would a reviewer see?** The reference tasks here all replace one existing line. In a [retrospective check](tables/completions/line_summary.csv) we kept only suggestions that passed the existing filter and changed exactly one line, with no insertions or deletions. After the name, ten accepted answers repeated the source verbatim and six more broke the line constraint. This left **43 exact and 13 incorrect**. With a free start it left **29 exact and three incorrect**. One wrong answer changed a seed from 751 to 48 while leaving the requested output limit at 24. The experiment measures how much a known constraint narrows review. It cannot tell whether a valid-looking change is correct. [Each decision](tables/completions/line_review.csv)

The parenthesis seems predictable, but Qwen often reads it together with what comes next. In all [36 examples](tables/completions/argument_tokens.csv) the first token after the name contained both the opening parenthesis and some or all of the first argument. Qwen picked the reference token in [all 24 one-token checks](tables/completions/next_choice.csv) on the larger project when allowed to start at this boundary. Given just the extra parenthesis, it picked a newline 23 times. Supplying the complete fragment in either one piece or two restored agreement on [the next token](tables/completions/next_split.csv) in all 24 cases. This diagnostic says nothing about later tokens. See the [prior study of partial tokens](https://arxiv.org/abs/2601.23223) and [Guidance's token healing](https://guidance.readthedocs.io/en/latest/example_notebooks/tutorials/token_healing.html).

#### Can a named completion start sooner?

Supplying the name used to bypass the CPU token cache. We verified all 5,589,471 input token positions across 114 continued prompts before timing the extended cache. On two successive workers it reduced the 72 named commands from 67.93 to 61.75 seconds. To check the effect of launch order we alternated the same commands with and without `--no-text-cache` on one worker.

| Project | Whole prompt | Reuse unchanged text | Median paired wait saved | Exact per setting |
|---|---:|---:|---:|---:|
| 32K | 19.69 s | 18.11 s | 68.5 ms | 13/24 |
| 49K | 22.82 s | 20.76 s | 90.0 ms | 16/24 |
| 65K | 25.49 s | 22.78 s | 115.5 ms | 14/24 |
| All | **68.01 s** | **61.65 s** | **89.0 ms** | 43/72 |

All 72 commands showed text sooner and finished faster. The replies, stop reasons and GPU cache hits matched. The [saving on warm commands](tables/completions/name_cache_summary.csv) was **9.35%** (8.55 to 10.16% resampling functions). Counting three initial reads drops it to 4.6%. This is an effect of reusing CPU tokenization. Both settings supplied the same function name. [Individual comparisons](tables/completions/name_cache.csv) · [Explore the timings](explorer.html#name-cache)

### Does returning a smaller edit save time?

We asked for a complete Python function or a JSON list of literal replacements and identifier renames. Both methods use the same two user messages, six proposals, a 768-token limit and the same structural checks. We reconstructed suggested functions without running the code. Set A repeats the 24 additional functions above. Set B draws 24 others from two earlier collections. Each set uses both file sizes.

| 48 attempts per set | Whole function | Compact changes | Estimated fallback |
|---|---:|---:|---:|
| A, exact suggestions | 32 | 15 | 36 |
| A, elapsed | 83.09 s | 52.88 s | 105.38 s |
| B, exact suggestions | 29 | 11 | 30 |
| B, elapsed | 81.00 s | 44.86 s | 108.05 s |

For the nine tasks in B where both approaches produced the right code, compact changes took only 6.65 seconds, down from 14.29. That comparison leaves out the other 39 attempts. The parser rejected 36 compact changes in B and 31 in A. The fallback estimate charges the paired whole-function time after every rejection. We did not run an actual retry. A well-formed but wrong answer still passes the formatting checks. Focus keeps whole-function edits. [Output comparison](tables/function-edits/output_summary.csv) · [Resampling by function](tables/function-edits/output_intervals.csv) · [Every attempt](tables/function-edits/outputs.csv)

</details>

<details>
<summary>CPU tokenization, chat history and two simultaneous attachments</summary>

## How much of the wait is tokenization?

The client sends the full text even when the server can reuse the entire file. The CPU still has to render the chat and convert it to token IDs. [The text cache](text_blocks.py) reuses those IDs for unchanged pieces. A line feed followed immediately by a printable ASCII character other than a space gives a safe split in the pinned Qwen tokenizer. We look for a split between 8,192 and 12,288 characters. When a long line prevents that split, the server tokenizes the entire prompt as before.

We checked the backend fingerprint, tested 100 deliberately placed boundaries, and compared all **8,960,947 token positions** in 177 prompts using the vLLM chat renderer. Every ID matched. These inputs include repeated files and questions. The CPU timings below measured the Python snapshots without a running request to the GPU. Each median covers the eight questions after loading the file.

| Initial input | Tokenize full text | Reuse exact pieces |
|---:|---:|---:|
| 32,948 | 45.4 ms | 2.8 ms |
| 48,713 | 76.0 ms | 3.3 ms |
| 64,682 | 112.4 ms | 4.1 ms |

[CPU timing](tables/prefix-reuse/tokenization.csv) · [Renderer comparison](tables/prefix-reuse/token_match.csv) · [Boundary checks](token_trial.py)

### What changed for a real request?

We asked eight independent questions and eight questions in a conversation at each length. We repeated both sequences on one server, alternating whether the CPU could reuse the text and reversing that order in the second pass. Then we repeated the experiment with the short-query GPU change enabled. The initial file loads are excluded. All four conditions returned the same 48 correct replies with the same numbers of GPU cache hits.

| CPU reuse | GPU split | Median first text | Sum of initial waits | Complete replies |
|---|---|---:|---:|---:|
| Off | Off | 268 ms | 14.06 s | 16.72 s |
| On | Off | 184 ms | 10.72 s | 13.38 s |
| Off | On | 263 ms | 14.14 s | 16.71 s |
| On | On | **169 ms** | **10.38 s** | **12.95 s** |

CPU reuse brought first text forward in **all 48 pairs on each server**. With GPU splitting enabled, the median paired saving from the CPU change was 60, 77 and 99 ms in the three size bands. Total elapsed time with both changes fell by 22.5% from the first row. The GPU configurations ran at different times. [The four combinations](tables/prefix-reuse/attribution.csv) · [Independent and chat questions](tables/prefix-reuse/inputs.csv)

The GPU change alone had little effect on the overall total. Its benefit depended on what remained after the prefix hit. With CPU reuse enabled, it saved a median 5 ms on 20 questions with 46–58 new positions and 26 ms on ten with 78–91 positions. It applied to none of the remaining 18 questions, which needed 332–594 positions. Their median change was under a millisecond. [Paired results by remaining length](tables/prefix-reuse/followup_width.csv)

## Does Qwen read its own answer twice?

[Inspect an answer at each size](explorer.html#chat) · [Inspect the three-turn conversations](explorer.html#dialogue) · [Try the optional client](HISTORY.md) · [All pairs](tables/file-chats/chat_pairs.csv)

Qwen's standard history formatting discards the fixed, empty marker that starts a non-thinking answer. Each time the client sends a prior answer back, the server can lose the match before the first generated word. We kept that marker in the outgoing history and measured a real follow-up after a long response. The ordinary client is unchanged. Keeping the marker can alter future answers.

| File | Longer hits | Usual first text | Keep marker | Exact tickets | Whole time, usual | Whole time, keep |
|---|---:|---:|---:|---:|---:|---:|
| 32K | 6/8 | 517 ms | 168 ms | 8/8 each | 42.15 s | 39.67 s |
| 49K | 6/8 | 671 ms | 284 ms | 8/8 each | 114.95 s | 135.03 s |
| 65K | 7/8 | 732 ms | 183 ms | 8/8 each | 116.93 s | 180.09 s |
| All | 19/24 | **632 ms** | **180 ms** | 24/24 each | **274.03 s** | **354.79 s** |

The first-text columns are medians for the follow-up alone. The median paired reduction was 308 ms. Adding up complete follow-ups gives **14.79 to 6.74 seconds**. In the [14 pairs with both writing prompts warm and both writing replies identical](tables/file-chats/chat_stability.csv), the follow-ups took 7.15 versus 3.40 seconds. We did not grade the writing.

[Re-encoding the text](tables/file-chats/chat_tokens.csv) showed that ordinary history diverged four tokens before the end of every original input. Keeping the marker preserved the entire re-encoded response 23 times. One conversation matched up to the last three tokens of the answer. The [server counters](tables/file-chats/chat_summary.csv) showed 13,696 additional tokens reused on the GPU. A longer textual prefix helps only when a corresponding checkpoint survives.

**The complete conversations took longer in this run.** The final columns include writing the preceding answers. Both exclude six initial loads and cooling pauses between requests. Alternating between two cache namespaces, the usual group had five full reloads during writing and the other group had eight. Each cost about 22 or 33 seconds. The marker is added only after that writing request. Different arms can also evict earlier work from the same GPU. These data do not establish a general session speedup.

### Can it recall the code it just wrote?

We opened the same 65K log in two sessions. We asked for a Python function, then for its name, then for the first parameter. The answers had to match the first definition in that conversation’s generated text. Both clients got **16 of 16 identifiers right**, even though four of eight code answers in each group ran out of tokens. The programs matched in six pairs. We never ran them.

Retaining the marker gave earlier text in **all eight** name questions. Median waits fell from **915 to 404 ms** on the name and from **129 to 87 ms** on the parameter. In total these questions took 9.61 and 4.07 seconds. Including the code requests, the totals were 196.14 and 256.71 seconds. The usual condition reloaded the file four times during coding and the other condition six. Both totals exclude two initial reads and pauses. [Inspect the code and answers](explorer.html#dialogue) · [Summary](tables/file-chats/chat_dialogue_summary.csv) · [Every comparison](tables/file-chats/chat_dialogue.csv)

### What happens in one continuous chat?

We opened each of two new 49K logs in the [terminal client](HISTORY.md). After a reset, four writing requests alternated with four ticket lookups in one chat. Both methods ran on each log. Each went first once. No request after the reset had to reread the entire file.

| Across the two logs | Ordinary | Keep header |
|---|---:|---:|
| Correct tickets | 8/8 | 8/8 |
| Median wait for a ticket | 490 ms | 222.5 ms |
| Complete ticket replies | 4.55 s | 2.10 s |
| Writing tokens | 5,412 | 4,448 |
| All 16 requests | 43.01 s | 30.30 s |

The marker brought first text forward on seven ticket questions. Only one followed identical visible histories. Seven of eight writing replies changed. Two ordinary replies reached the output limit and none with the marker did. Both individual conversations took less request time, partly because the replies were shorter. These totals exclude four opens (45.52 seconds) and checks and cooling between prompts (44.06 versus 23.46 seconds). Each second open reused the first. [Paired turns](tables/file-chats/terminal_history.csv) · [Session summary](tables/file-chats/terminal_history_summary.csv)

## Can two chats keep their files?

[See the missing pages](explorer.html#file-priority) · [Request pairs](tables/file-chats/file_chat.csv) · [Time breakdown](tables/file-chats/file_chat_summary.csv) · [Try Focus Pair](TWO-CHATS.md)

The same log can be loaded twice under independent cache keys. We alternated between the two chats, each time asking for a long answer and then a ticket number. The initial loss of the 49K and 65K logs in the [history trial](#does-qwen-read-its-own-answer-twice) led us to try a change in eviction order. For two active attachments the worker remembers how to find the earlier attention pages and the state needed to resume at the file boundary. If all of them still exist, it moves unused entries to the back of the eviction queue. The worker allocates no extra pages. Other files can be evicted sooner.

**Use this on a single private worker.** The two slots are shared across requests. The [worker](active_files.py) identifies an attachment by the cache key after the first 576 tokens of its rendered prompt. Two files that start with the same long header in the same cache group can share that key. The newer path then replaces the older one in the list. Ordinary vLLM matching still checks the actual prefix. This limits what the policy can retain.

| Input | Order | Full reloads | Writing wait | Total requests | With pauses |
|---|---|---:|---:|---:|---:|
| 49K | Usual first | 7/16 | 159.38 s | 295.12 s | 395.39 s |
| 49K | Priority second | 0/16 | 1.43 s | 136.44 s | 209.92 s |
| 65K | Priority first | 0/16 | 1.95 s | 162.24 s | 241.94 s |
| 65K | Usual second | 6/16 | 199.50 s | 359.09 s | 500.56 s |

Writing wait sums time to first text across the sixteen writing requests. Total requests includes two initial reads, writing and sixteen ticket questions. The [last column](tables/hardware/elapsed.csv) also includes pauses and checks between requests. Both settings got every ticket right.

Every full miss lacked at least one of the three recurrent entries at the end of the shared log. In six of seven 49K misses all 84 earlier attention pages were still present. At 65K there were also earlier gaps on all six misses. Ordinary priority lost at least one checkpoint component on sixteen writing requests overall. Three still found a shorter prefix.

**At 65K the median hid the improvement.** It was 119 ms to first text on the typical writing request and 124 ms with priority. Preventing six waits of about 33 seconds mattered much more. Both produced 11,608 writing tokens. Fifteen of sixteen writing replies matched at 65K, but just three of sixteen matched at 49K. The log and order changed between sizes. We did not grade the writing. The experiment covers a particular sequence of long responses that put pressure on one GPU. A single warm chat without reloads has little to gain.

### What happened in two terminals?

[Compare the two terminals](explorer.html#two-files) · [Matched requests](tables/file-chats/two_files.csv) · [Block totals](tables/file-chats/two_files_summary.csv)

We opened **different files** in two terminal processes sharing an ordinary cache, without separate salts. Each pair of logs was tested both ways on fresh servers, alternating between the two clients. The 896-token version started with four reset exchanges on each log, then continued from the fourth twice. Replies to all 52 requests matched between settings. All 24 writing replies hit the length limit. Both policies answered all 28 ticket questions correctly.

There were **no complete reloads** with either setting. The usual policy fell back from 48,896 to 48,384 cached tokens on one request. File priority reduced that wait from 437 to 108 ms. The other 51 hit lengths agreed. Total client time was 272.95 and 272.72 seconds. The larger difference including cooling came mainly from 45.49 versus 38.26 seconds of pauses.

The [longer comparison](tables/file-chats/two_files_long.csv) used new logs, a 1,536-token limit and eight writing tasks per file. We reset each terminal before each writing task. All 34 replies and hit lengths matched, including both opening requests. The two settings took 153 seconds each. Two of sixteen writing replies reached the length limit.

| Files | Reply limit | Requests per setting | Full reloads | Client seconds | With checks and pauses | Tickets per setting |
|---|---:|---:|---:|---:|---:|---:|
| [49K and 65K](tables/file-chats/two_files_summary.csv) | 896 | 52 | 0 → 0 | 272.95 → 272.72 | 320.83 → 313.41 | 28/28 |
| [49K and 65K](tables/file-chats/two_files_long_summary.csv) | 1,536 | 34 | 0 → 0 | 153.00 → 153.00 | 192.76 → 194.84 | 18/18 |
| [65K and 65K](tables/file-chats/two_files_large_summary.csv) | 1,536 | 34 | **4 → 0** | **300.30 → 171.36** | **369.96 → 180.25** | 18/18 |
| [Two new 65K logs](tables/file-chats/two_files_repeat_summary.csv) | 1,536 | 34 | **6 → 0** | **361.95 → 167.00** | **422.35 → 207.84** | 18/18 |

Read the arrows from usual to file priority. The settings used identical prompts within each block. The longer comparison also changes tasks, reset frequency and files.

**Adding a second 65K attachment changed the outcome.** We held file B and all the long prompts fixed, replaced A with a larger log, and ran file priority first. The ordinary policy lost the entire prefix four times. In two cases even the full set of 113 earlier attention pages was still present. Priority retained both files throughout. Summed time to first text for writing fell from 133.58 to 1.78 seconds. After the two initial reads the 32 requests took 234.02 and 105.31 seconds, **55% less time**. The first two reads still took about 66 seconds.

[Ten of sixteen writing replies matched](tables/file-chats/two_files_large.csv) and all ticket answers were correct. The priority run actually wrote more tokens, 12,647 versus 12,203. We did not grade the writing. The experiment changes the contents of one file and the order of the workers. It does not establish a universal size threshold.

**On two new 65K files we reversed the order again.** The usual policy needed six complete reloads. File priority avoided all six. On the seventh writing request about A, the usual cache held the complete final checkpoint but only 106 of the 113 earlier attention pages. Keeping just the file boundary could not have saved that request. [Twelve of sixteen writing replies matched](tables/file-chats/two_files_repeat.csv).

Across the two 65K comparisons, client time fell from **662.25 to 338.36 seconds** including four initial reads. The first reads took 132 seconds either way. On the other 64 requests the saving was **61.1%** (529.96 versus 205.93 seconds). We asked the same questions across these two comparisons. The totals describe these sequences on one GPU. They are not estimates for two arbitrary chat sessions.

</details>

<details>
<summary>Page boundaries and smaller matching units</summary>

## What if the shared file ends inside a page?

A 48,977-token request in the middle band reused 48,384 positions. A 65,336-token request reused 65,280. The smaller file thus left 593 new positions to process and the larger file left 56. For this workload the distance to the last matching state mattered more than length alone.

A checkpoint needs a match in every recurrent group and in full attention. [The file-end experiment](file_end.py) places a state on a 64-token boundary near the end of the shared file. If the attention page has already been computed farther than that point and the hashes agree, it can have a second lookup key for the shorter prefix. A later request still has to match vLLM’s token hashes. The trials also exercise changed values in the same page and returns to older versions. [Test design](PROTOCOL.md#where-the-shared-file-ends)

We varied the exact position where a log ended. On nine targeted files, a normal BF16 page boundary left between 75 and 587 tokens to process again. With an entry in both caches, all nine first follow-ups needed 75 tokens. Eight got faster. The remaining file already had a checkpoint in the right place.

| Cache and rule | Median first follow-up | Median second follow-up | All 18 follow-ups | Including nine first reads |
|---|---:|---:|---:|---:|
| BF16, previous page | 226 ms | 231 ms | 5.51 s | 215.42 s |
| BF16, closer recurrent state | 235 ms | 239 ms | 5.64 s | 215.42 s |
| BF16, both entries | **93 ms** | **98 ms** | **2.56 s** | **212.40 s** |
| INT8, previous page | 314 ms | 312 ms | 7.79 s | 217.58 s |
| INT8, closer recurrent state | 316 ms | 315 ms | 8.09 s | 217.80 s |
| INT8, both entries | **107 ms** | **108 ms** | **2.69 s** | **212.48 s** |

The same logs on INT8 left up to 1,035 tokens after the previous page. Indexing brought all nine targeted first follow-ups down to 75. The three control files already had a matching entry. Their six follow-ups took 0.66–0.68 seconds combined in each condition. Each cache format yielded 108 correct answers. The handpicked endings isolate the mechanism. They do not estimate the frequency of a troublesome ending in daily work.

[BF16 timings](tables/prefix-reuse/endings.csv) · [INT8 timings](tables/prefix-reuse/endings8.csv) · [BF16 summary](tables/prefix-reuse/ending_summary.csv) · [INT8 summary](tables/prefix-reuse/ending_summary8.csv)

**Can an edit within the indexed page expose stale text?** We changed the last six-digit ticket in each of three files and went back and forth between three versions. Both [BF16](tables/prefix-reuse/versions.csv) and [INT8](tables/prefix-reuse/versions8.csv) returned the expected number on all 24 requests apiece. On all six first visits to a changed version in each format, reuse stopped at the start of the page containing the edit. This test covers one pattern of changes under serial requests. It cannot exclude other cache errors.

### Did this matter for ordinary questions?

We replayed the earlier chat and lookup sequences on BF16 before and after the file-end change, with the CPU token cache and the faster page copy active both times. Each row includes eight independent questions and eight chat turns. We count the time for all replies after opening the file.

| Band | More prefix reused | Median first text, before → after | Time for 16 replies, before → after |
|---|---:|---:|---:|
| 32K | 9 | 218.3 → 78.5 ms | 3.25 → 1.92 s |
| 49K | 9 | 412.5 → 107.0 ms | 5.32 → 2.50 s |
| 65K | 0 | 99.5 → 98.8 ms | 2.60 → 2.61 s |

All 48 answers stayed identical and correct. The **24 independent questions** accounted for most of the difference. Their replies took 7.22 seconds before and 3.61 after. Chat retains previous questions, so fewer turns share just the file. Its 24 replies took 3.95 seconds before and 3.43 after. Each sequence used a specific file ending, so the 49K result does not generalize to every file of that size. The before and after runs used separate workers. [Compare hit lengths and timing by workload](tables/prefix-reuse/file_index.csv)

On INT8, the same 48 answers stayed identical and correct. The independent questions took 7.18 seconds before and 3.77 seconds after. The conversation took 4.04 and 3.61 seconds. The 48 replies fell from **11.22 to 7.38 seconds**.

For the Python snapshots, a shorter hit on one request outweighed two longer hits on the same file. After the index change, the late edit on the 49K snapshot lost one 1,152-token page of reuse and waited 2.27 seconds instead of 1.64 seconds. The [27 INT8 project lookups](tables/overview/files.csv) took 188.86 seconds with indexing and 188.10 seconds before. All 27 answers were unchanged.

**Writing changed even when the questions did not.** In [the 36 longer requests](tables/overview/writing_rates.csv), indexing moved the start of some prefills. Qwen returned different text on 23 requests, including 11 of the 18 greedy requests. All 12 writing replies in the 65K band stayed identical. On BF16 the full set streamed at 151.1 tokens/s with indexing and 150.5 before. The two sets of outputs had 13,094 and 13,107 tokens respectively. We cannot infer a writing quality improvement from these timings.

On INT8, adding the file index changed 22 of the 36 writing replies, including ten at temperature zero. The model generated 12,774 tokens with indexing and 13,484 without. The complete replies took 81.6 and 87.2 seconds respectively, even though streaming slowed from 166.0 to 162.3 tokens/s. Both shorter answers and reduced waits matter in this comparison.

### Can a smaller matching unit save another few milliseconds?

On the BF16 worker, keeping a prefix key every 32 tokens instead of every 64 preserved another 32 tokens on 37 of the 48 follow-ups that reused text on the CPU. Both workers gave the same correct answers on all 102 requests, including the matching questions without CPU text reuse. Each used the same 576-token physical pages.

| Reused text | Replies | Median first text, 64 → 32 | All replies, 64 → 32 |
|---|---:|---:|---:|
| Independent questions | 24 | 98.6 → 74.1 ms | 3.607 → 3.164 s |
| Ongoing chat | 24 | 90.0 → 94.6 ms | 3.428 → 3.317 s |
| Combined | 48 | 97.1 → 76.4 ms | 7.034 → 6.481 s |

For the same 48 requests without CPU text reuse, total time changed from 10.305 to 10.140 seconds. The six initial loads took 140.15 and 138.87 seconds. These are separate runs. The 24 independent questions repeatedly use the same three endings, which limits the evidence for a general improvement. [File index comparisons](tables/prefix-reuse/file_index.csv) · [Encoding controls](tables/prefix-reuse/inputs.csv)

</details>

## What did we check for accuracy?

All experiments used block verification against Sprint's approximate scorer. The scorer ranks candidates using a quantized output projection and recomputes the top 64 scores with the original weights. We did not enable relaxed verification. The scorer, attention arithmetic, sampling and cache precision can still change an answer.

In a [short audit](tables/overview/runs.csv) of 30 questions with two seeds each, the original, revised BF16 and revised INT8 services all scored 37 of 60. The same attempts passed. Five of the 60 replies differed from the original on BF16, two on INT8. We compare the code suggestions to specific expected functions and the retrieval answers to the known tickets or argument values. No score in this study measures the factual quality of open-ended writing.

Across the [385 matching BF16 requests](tables/prefix-reuse/file_index.csv), the new index led to a longer prefix hit 94 times and a shorter one zero times. Exactly 361 replies were unchanged. The differences were 23 writing requests and one 49K code edit that hit its output cap on both runs. The same 48 of 72 edits passed after removing one enclosing fence. The attempts took 119.32 seconds with the extra index and 124.16 without it. These totals exclude the initial file loads.

On INT8, 94 of the 385 requests reused more tokens and one reused fewer. Exactly 361 replies were unchanged. Of 72 code edits, 46 matched with and without the index. One match was gained and one was lost. Edits after opening each file took 111.25 seconds with indexing. The new file clients use the indexed services. We kept BF16 as the default because its code score was slightly higher on these tasks. With 24 different functions, two extra matches in 72 attempts are weak evidence for a general accuracy difference.

A [temperature cutoff](PROTOCOL.md#configurations) ended our first INT8 indexed edit run after 60 edits. We waited for the machine to cool, then ran it again from the start. All 63 previous replies, including the three opening questions, and all 63 hit lengths matched. The edit results use the complete run only.

## Reading the timing data

Each [request trace](data/) stores one JSON object per line, including the model reply, request digest, token counts, chunk times, cache hits and timing counters. The separate [kernel](data/wide/micro.trace) and [component](data/wide/components.trace) runs contain GPU timings and numerical errors. [requests.csv](tables/overview/requests.csv) is the request index. [runs.csv](tables/overview/runs.csv) compares graded outcomes, exact text, cache misses and time. [gpu.csv](tables/hardware/gpu.csv) summarizes sampled device memory and temperatures. [board.csv](tables/hardware/board.csv) estimates energy for whole sequences. [elapsed.csv](tables/hardware/elapsed.csv) measures wall time on the later launches, including explicit cooling pauses.

* `first_ms` includes the time to obtain a suffix length when requested. It excludes process launch, server startup, loading a local file, creating test fixtures and scraping metrics.
* `prefill_ms` comes from the inference server's prefill counter. It measures one request. JSON encoding, loopback transport and returning text contribute to the user's longer wait.
* Streaming rates divide tokens received after the first chunk by seconds from the first chunk to the last. Pooled rates sum the counts and intervals first. `total_ms` includes the initial wait.
* `reused` counts matching prompt tokens from the server, checked against the prefill counters. It includes chat-template tokens where applicable. A token reused in an earlier turn can be evicted before a later turn.
* `passed` covers answers scored directly from the reply. `reconstructed_exact` is the separate whole-code score for the two output formats. The output trial adds `post_ms` for processing to the request time and retains any rejection reason. Empty score fields mean the check does not apply.
* All requests are serial. The same machine also hosts build runners. Cache contents, host scheduling, compilation, GPU clocks and starting order can affect the timings. A single request at a given edit position is an observation, with no replication at that exact position.
