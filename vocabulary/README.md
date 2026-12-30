# What ends a draft early?

When Qwen rewrites a function, the source contains many of the identifiers, spaces and punctuation the model needs next. The original English shortlist omits some of these tokens. On **24 fresh edits**, 650 of 661 missing token occurrences were already in the input. In the warm run, **569 of 651** short, nonfinal four-draft blocks ended on an omitted token.

[Read the protocol](PROTOCOL.md) · [Inspect the tasks](fresh.json) · [Check the block counts](boundaries.csv) · [Replay](REPLAY.md)

## A control with identical output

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

The client recorded cumulative token counts. The original generation IDs were unavailable. We re-encoded visible text, allowed one stop token and required exact agreement on length, first token, number of blocks and block sizes. With that reconstruction, all 661 missing tokens landed at block ends in both settings on the repeat. At four drafts, 92 were already at the full block limit. A token at the limit does not explain an early stop. The other 569 account for 87.4% of early boundaries. In the first pass one stream merged several events and failed the alignment check. We retained it for timing and excluded it from the boundary analysis. The counts support the mechanism without establishing a unique tokenization or the speed of a different drafter.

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
