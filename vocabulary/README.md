# What ends a draft early?

Giving Qwen's drafter the identifiers in the source made every one of **24 fresh edits** finish sooner. With a better static list and up to 256 input tokens the same 5,194 output tokens took **15.88 seconds instead of 19.78**. First text took about 93 ms either way. Eighteen edits were correct and all six mistakes survived. These are paired, serial measurements on an RTX 3060.

[Inspect the blocks](../explorer.html#edits/1) · [Read the protocol](PROTOCOL.md) · [Inspect the tasks](fresh.json) · [Check the block counts](observed.csv) · [Replay](REPLAY.md)

## Measured on the GPU

All four lists use the same projection shape, Sprint 4B target, four proposals, vLLM 0.36.0 block verifier and rendered prompt. English ranks tokens from word frequencies. Output uses an existing list built from model replies. The two adaptive versions replace up to 256 of 40,960 ordinary rows with IDs from the current prompt. Normal verification still uses the approximate Sprint target. This test makes no claim of equivalence to full-precision Qwen.

| Drafter | Rounds | Accepted | Seconds | Overall tok/s | Streaming tok/s | Exact edits/min |
|---|---:|---:|---:|---:|---:|---:|
| English | 1,396 | 68.4% | 19.78 | 262.6 | 298.0 | 54.6 |
| Output | 1,172 | 86.2% | 17.02 | 305.1 | 354.4 | 63.4 |
| English + input | 1,085 | 95.1% | 15.96 | 325.3 | 382.8 | 67.6 |
| Output + input | 1,079 | 95.7% | 15.88 | 327.1 | 384.9 | 68.0 |

The table covers the 24 new edits. All 24 answered with identical token IDs across all settings. Compared with English, the elapsed reduction was **19.7%** for Output + input (95% paired bootstrap interval 17.5–22.3%) and **19.3%** for English + input (16.9–21.9%). Most of the benefit is available without changing the English ranking. The two sets of 24 archived edit prompts also improved, from 44.13 to 35.47 seconds combined with English + input. These include related functions with instructions in different places.

The number of rounds explains the gain. At four proposals the drafter can offer four IDs and the verifier can supply one more. A missing ID can only appear at the end of a block. The English list omitted 661 occurrences. **569 of the 651 early, nonfinal boundaries** occurred at those omissions. Adding tokens from the input reduced the missing count to 11 with English and zero with Output. For example, the third token in [the first function](../explorer.html#edits/1) spells `(expected`. The English drafter could not propose it. The verifier had to end the first block there, after two tokens. The adaptive drafter filled all five positions in that block.

## Different workloads

| New requests | Comparison with English | Overall tok/s | Time saved | Identical replies |
|---|---|---:|---:|---:|
| 24 edits | Output + input | 262.6 → 327.1 | 19.7% | 24/24 |
| 12 code generations | Output | 226.5 → 264.3 | 14.3% | 12/12 |
| 24 everyday messages | Output | 190.3 → 194.2 | 1.5% | 2/24 |

* **New code.** All 12 greedy requests finished sooner. The 95% interval for elapsed savings is 12.3–16.5%. The seven naturally stopped generations took 20.19 versus 17.00 seconds. Five pairs hit the same length cap. Functional correctness was not scored. Changing just the input slots in the English list saved 1.1%. Adding prompt tokens to Output eliminated only one more round across the entire group. One of these runs had a 1.26-second gap and a major page fault.
* **Chat.** Output finished earlier in 13 of 24 pairs. The interval for elapsed savings spans −3.0 to +5.9%. Twenty English replies and 21 Output replies stopped naturally. Sampling at temperature 0.7 can produce different text after a proposal change. Neither this comparison nor the 30 older messages establishes a consistent time saving on conversation. On 12 identical greedy stories, the fixed-list time difference was under 1%.
* **Short checks.** All four settings passed the same 18 of 30 exact tasks. These are a small regression check. They cannot establish general model quality.

## What was timed

The isolated vLLM engine ran in one process. Each prompt received all four settings in a balanced order. The timer includes rendering, list preparation, submission and detokenization. Median host time to prepare the adaptive output list on the fresh edits was 0.95 ms. GPU work can continue asynchronously and is reflected in the first-token and completion times. Prefix caching was off. Timing includes failures and capped outputs. The intervals resample entire paired prompts 10,000 times. These are exploratory comparisons on one machine, without adjustment for multiple comparisons.

The [raw study](data/lists/) includes 768 measured responses, eight primes and half-second GPU samples. Across 226,876 generated tokens the [audit](proof.py) found **no excluded token inside a block** in 74,263 verification rounds. For this run the prompt IDs were reconstructed from the fixed single-message template and checked against input lengths and insertion counts. The observed output IDs came directly from vLLM.

The separate engine took **1,294.8 seconds** to load under an I/O limit with active builds. Priming took 30.8 seconds. The existing service stayed resident and did not serve the experiment. Board usage rose from 6,529 to 11,353 MiB. During measurement, the median board temperature was 74.25 °C and the maximum was 77.69 °C. The monitor recorded no software thermal slowdown. The launcher paused between groups of four when the board reached 77 °C. Engine initialization, priming and cooling are excluded from per-request rates.

[Request-level logs](data/lists/result.jsonl) · [Group totals](summary.csv) · [Paired intervals](paired.csv) · [Extra contrasts](secondary.csv) · [Stopped and capped subsets](cohorts.csv) · [Hardware samples](device.csv) · [Longer proposals](LENGTHS.md)

## Independent HTTP control

The Stride client can request four or six proposals for each verification step. We tested both orders on the same RTX 3060, with the 4B Sprint target, temperature zero and normal block verification. Each pass produced 5,194 tokens per arm. All 24 responses were byte-identical across settings and between passes. Eighteen exactly matched the specified change after stripping outer whitespace. A fast incorrect edit still counts as a failure.

| Pass | Drafts | Seconds | Overall tok/s | Streaming tok/s | Median first text | Worst first text |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 4 | 24.81 | 209.4 | 298.8 | 103 ms | 5,016 ms |
| Initial | 6 | 19.10 | 271.9 | 322.7 | 97 ms | 436 ms |
| Reversed, primed | 4 | 19.86 | 261.5 | 298.5 | 98 ms | 174 ms |
| Reversed, primed | 6 | 18.59 | 279.4 | 322.2 | 97 ms | 178 ms |

The first four-draft edit encountered 45 engine major faults. A five-second delay dominates the initial elapsed-time comparison. On the repeat we exercised the longer prefill path before timing, reversed the order of the two settings and observed zero major faults. **Six finished sooner on 24/24** in the repeat. Its 6.39% reduction in total time has a 95% paired bootstrap interval of 5.13–7.64%. The streaming rate improved by 7.94% (6.26–9.68%). Resampling uses whole prompts, 10,000 draws and a fixed seed. These intervals describe variation within this small workload.

Four drafts took 1,396 verification steps. Six took 1,155. Longer steps cost more, but enough steps disappeared to finish earlier. The first run also recorded 24 ordinary chat prompts at 190.3 tok/s overall and 12 fresh coding prompts at 226.4. Three chat replies and five code replies hit the 1,024-token limit. Their rates describe the text delivered up to that point. We did not score those replies for accuracy.

[Per-run table](summary.csv) · [Paired intervals](paired.csv) · [Initial streams](data/installed/result.jsonl) · [Reversed streams](data/installed-reverse/result.jsonl)

## Why the vocabulary matters

A verification step with `k` proposals can emit at most `k+1` tokens. The model accepts some draft tokens and can emit a final token from the target. Only that last token can be outside the draft list. So, for a known output, begin just after the first token and cut each block at either the next missing ID or the `k+1` limit, whichever comes first. The rule is optimal under this idealization. Every missing ID forces a boundary. Between two such boundaries, the block-length cap gives a lower bound by division and rounding up. The rule attains it.

| Drafts | Actual steps | Minimum with English list | Minimum with output list | Minimum with output list and prompt IDs | Unrestricted minimum |
|---|---:|---:|---:|---:|---:|
| 4 | 1,396 | 1,366 | 1,132 | 1,046 | 1,046 |
| 6 | 1,155 | 1,098 | 851 | 749 | 749 |

These minima assume a perfect drafter within the list. They describe a theoretical limit on step count. The existing English list alone accounts for 320 of the 350 steps above the unrestricted minimum at four proposals. The remaining 30 reflect imperfect prediction or the simplifying assumptions.

The HTTP client recorded cumulative token counts. The original generation IDs were unavailable. We re-encoded visible text, allowed one stop token and required exact agreement on length, first token, number of blocks and block sizes. With that reconstruction, all 661 missing tokens landed at block ends in both settings on the repeat. At four drafts, 92 were already at the full block limit. A token at the limit does not explain an early stop. The other 569 account for 87.4% of early boundaries. In the first pass one stream merged several events and failed the alignment check. We retained it for timing and excluded it from the boundary analysis. The independent in-process run subsequently reproduced the four-draft counts with the original generated IDs.

## Shortlists

* **English** uses 40,960 IDs ranked from [wordfreq](../rtx3060/qwen35/warm/SOURCES.md), the deployed setting.
* **Output** uses [HyperQwen's published list](vendor/README.md). Sixteen IDs overlap a separate mandatory set of 288 tail rows. We replace those entries with the first missing English IDs. The [preliminary comparison](../rtx3060/qwen35/coverage/results.csv) used the unpadded version.
* **Mixed** ranks the union using 48 earlier replies from separate prompts, an English rank prior, a low-ID prior and membership in HyperQwen. The [ranking function](screen.py) caps the influence of repetitions at three observations. We screened widths from 512 through 40,960.
* **+input** reserves the last 256 rows, adds missing prompt tokens by count and fills unused slots with the original rows. The offline analysis sees the plain user message. The in-process experiment sees the rendered token IDs, including the chat template. The 288 special rows remain separate.

| Held-out group | Replies | English | Output | English + input | Output + input |
|---|---:|---:|---:|---:|---:|
| Edited functions | 24 | 87.21% | 95.55% | 99.79% | 100.00% |
| New code | 12 | 86.96% | 96.67% | 87.64% | 96.71% |
| Everyday messages | 24 | 95.88% | 98.71% | 96.00% | 98.72% |

The distinction between copying a source and writing new code matters. Supplying the input pieces recovers nearly all the missing tokens for edits. For new code it still leaves 1,184 misses with the English list. On edits alone, **512 ordinary rows** including the prompt slots cover 99.63%. This result motivated a separate reduced-width test. English prose needs broader vocabulary.

[Discovery screen](coverage.csv) · [New prompt screen](holdout.csv) · [Boundary details](boundary_cases.csv) · [Exact tasks and changes](fresh.json)

## Longer blocks and copy proposals

On the same 24 edited functions, [combining eight proposals with prompt adaptation](LENGTHS.md) saved 27.2% against the six-proposal edit setting. Then we asked whether the draft model itself was necessary for small edits. The [GPU lookup comparison](../lookup/README.md) uses 24 different functions to test that question. The [foreground terminal](TERMINAL.md) offers both approaches for a prepared GPU host.
