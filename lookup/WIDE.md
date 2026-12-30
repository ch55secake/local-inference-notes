# How far can we extend a copy proposal?

**Stop at 15 for this setup.** The original plan exceeded the GPU cache budget. We amended the larger width to 19 before measuring any replies. It needed fewer verification rounds, but each round took longer. Choosing the source position more carefully helped on the new Go and JavaScript functions.

[Original plan](#original-plan) · [Capacity amendment](#capacity-amendment-before-the-first-timed-request) · [Compare widths](../explorer.html#wide/5) · [Compare copy rules](../explorer.html#align/5) · [Use the editor](EDITOR.md)

## Go and JavaScript results

One process answered one request at a time. All four routes produced identical IDs on every matched input. Each row includes two passes through 16 functions, totaling 10,744 output tokens. Overall throughput includes input rendering, the initial wait and detokenization.

| Rule | Proposed | Rounds | Median ms per round | Seconds | Overall tok/s | Streaming tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Native | 15 | 892 | 15.89 | 18.84 | 570.2 | 748.9 |
| Native | 19 | 730 | 19.74 | 18.94 | 567.2 | 743.6 |
| Weighted | 15 | 792 | 15.90 | 17.14 | 626.9 | 851.0 |
| Weighted | 19 | 656 | 19.74 | 17.68 | 607.7 | 821.2 |

**Primary test.** The longer native proposal finished earlier in 9 of 32 pairs. The time saving was −0.5% (95% interval −4.4% to 3.4%). Both Python panels were slower at 19 as well. No route lost or recovered a correct answer.

**Secondary test.** At 15 proposals, weighted lookup finished sooner in 26 of 32 pairs. It saved 9.0% (interval 4.1% to 14.0%) and 8.3% after omitting one pair with major faults. The native request in that pair had a 184 ms visible gap. On Go the measured saving was 12.0%, on JavaScript 5.7%. The JavaScript interval includes zero. This comparison is exploratory, with eight functions in each language and no adjustment for testing several alternatives.

All settings passed seven of eight Go edits and eight of eight JavaScript edits on each pass. [The one mismatch](../explorer.html#align/11) illustrates a limitation of strict scoring. We asked for the comment `// Single request` on its own line. The model included the words `on its own line` in the comment itself. The instruction left that text unquoted.

## All 64 functions

In a [descriptive pool](wide_aggregate.csv) of all three panels, weighted 15 delivered **552.6 tok/s overall**, or 733.9 after first text. Native 15 delivered 531.1 overall. Both returned 34,510 tokens over 128 requests, with 50 of 64 functions exactly correct on each pass. Median first text for weighted 15 was 114 ms and the 95th percentile of visible gaps was 16.3 ms. Every reply stopped naturally. Weighted 15 is the default in the [editor export](EDITOR.md). On the 24 functions from the copy study alone, native 15 was slightly faster with an inconclusive difference.

**Repeatability.** Both passes produced identical IDs for all 256 prompt and setting combinations in this process. [Comparing the two launches](wide_cross.csv) at identical settings shows a limit to that result. One Python rename diverged at token 183 for both rules on both passes. The later engine returned `init_file` as the earlier [single-token control](ORIGINAL.md) had. Both versions failed the edit. The larger graph and context configuration changed between launches. We cannot identify the cause of the divergence.

**Operating conditions.** Startup took 744.4 s and warmup 20.9 s on the shared machine. During 512 measured requests, half-second samples peaked at 11,599 MiB on the card, up 5,070 MiB from the first sample. Peak temperature was 75.16 °C with no recorded software thermal slowdown. All four [console checks](wide/editor.json) streamed the requested change from 8 to 12 and stopped naturally. They followed timing and used 19 proposals.

[Measured requests](wide/) · [Rates](wide_summary.csv) · [Paired comparisons](wide_paired.csv) · [By language](wide_language_pairs.csv) · [Repeats](wide_stability.csv) · [GPU samples](wide_gpu.csv)

## Original plan

This protocol was written after the eight-proposal test and before seeing the original-head results. The [screen on fixed Python answers](screen.csv) estimates 453 weighted verification rounds at length 15 and 295 at length 31 on the 24 functions from the first study. At the longer length a round could take up to 53.6% longer and still cut the interval from first token to last if the replies and round counts held. On the same answers, the estimated native count falls from 489 to 329. Whether either rule gains time depends on the actual GPU cost and the supply of copyable spans.

## New tasks

The [16 additional functions](transfer.jsonl) are taken from the Go command and JavaScript results explorer at Git revision `95caec32121ef80cef4fba748d883bc08bb7d92d`. We alternate languages. Each has two requests to change literals, two to rename identifiers, two to insert a line and two to delete code. These functions are new to the model trials. Like the Python tasks, they are from the same project. [The generator](transfer.py) freezes the original code, operation and rendered input hash. The expected functions parse with `gofmt` or `node --check` as applicable. We evaluate full text after trimming outer whitespace with a natural stop. We never execute a generated answer. Correct indentation and formatting are part of this task.

The primary comparison uses **native GPU lookup at 15 versus 31** on the 16 Go and JavaScript functions. The eight-proposal study gave no clear reason to prefer custom weighted alignment to native n-grams. Also run weighted alignment at both lengths and test both earlier 24-function Python panels as secondary measurements. The target keeps the AWQ checkpoint's original output projection throughout. Compare widths within one process. There is no relaxed acceptance.

## Before measurement

Use four settings per prompt in two balanced rotations. Keep the two passes together when resampling prompts. Report elapsed time, output length, first text, strict passes, changed IDs, block counts, host stalls and streaming gaps. The primary interval uses 10,000 paired draws. To recommend a change require a positive lower bound on time saved and no loss of a previously exact function. Report changes in greedy replies even if the exact score is unchanged. Record the elapsed times of individual pairs even when no improvement is visible.

A long block needs temporary recurrent state for every position. The original GPU has limited space while the regular service stays resident. Use two captured widths with one live request. Try 31 where the measured allocation leaves room. If the memory estimate or actual startup rules that out, record the reason and use 23 as the alternative against 15. Never force a larger allocation by terminating another job or offloading scoring weights.

The longest earlier input needs 1,538 positions when we reserve its full output limit plus a block of 32. Both routes in the new process use a context of 1,600 positions. The earlier 1,536-position experiments keep their original settings.

After the last request, the [driver](wide.py) tests the [edit terminal](editor.py) on four separate examples. These exercise streaming through a callback with Python, Go and JavaScript, including the same Python request under both copy rules. They are recorded separately. Measurement calls have no callback.

## Capacity amendment before the first timed request

The 31-proposal launch stopped before warmup. vLLM 0.36.0 required 2.13 GiB for one request at 1,600 positions. The 1,408 MiB pool exposed 1.35 GiB after its null block. The first estimate incorrectly used two captured widths to count recurrent cache groups. This hybrid model actually has **three** groups of eight recurrent layers plus eight full-attention layers. The maximum width determines the state needed by every group. Changing the number of captured widths does not change this count.

For 23 proposals the corrected minimum is 1,520 MiB including the null block. With the original run's 4,578 MiB peak reservation and 1,080 MiB pool, replacing the pool would raise the estimate to 5,018 MiB. The experiment's allocator cap is 4,948 MiB. We therefore did not launch 23. We use **19 against 15** for the same prompts, policies, endpoint and scoring criteria. The new allocation includes a spare block beyond the minimum. We retained at least 128 MiB of estimated allocator space for shape-dependent changes. The original output and recurrent state precision are unchanged.

The [capacity calculation](capacity.py) reconstructs this estimate, including the blocked attention layout. The [first stage](../provenance/wide-initial.sha256) can be reconstructed with `python3 -SB lookup/wide.py /fresh/path --first-attempt`. It is excluded from all timing tables because no requests ran.

## Reproduce

Use the same [host environment](../vocabulary/REPLAY.md#live-in-process-engine) as the previous study.

```sh
# From the checkout
python3 -SB lookup/capacity.py
python3 -SB lookup/wide.py /path/to/fresh-stage

# From that stage on the prepared GPU host
bash scope.sh "$BASE" --width 19
```

Analyze the included records with `python3 -SB lookup/wide_results.py` followed by `python3 -SB lookup/stability.py --wide`. For just the editor on an otherwise idle GPU, export `python3 -SB scripts/export_terminal.py /path/to/prompt-editor.zip --editor 19`. This sets the maximum graph size. The default request uses 15.
