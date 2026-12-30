# Does copying beat a neural draft on the same verifier?

Frozen on 30 December 2026 before measuring the new prompts. The [first vocabulary study](../vocabulary/README.md) motivated testing longer drafts. The [old non-hybrid Qwen3 study](../rtx3060/FASTER.md) motivated testing a copy proposal. Both questions can be tested on one resident Qwen3.5 engine.

## Selection and scope

Use only requests that ask for a whole edited function. No change to the ordinary sampled chat route. We chose an existing [alignment kernel](../rtx3060/rake_align.py) after the [fixed-answer screen](screen.csv) on prior prompts. The screen predicts fewer rounds on edits for weighted matching than standard n-gram lookup. It predicts poor performance when writing new code. It has no timing model.

The primary panel consists of [24 new functions](tasks.json) from the research scripts at Git revision `7c7853ea6f16fa019625e9f5c627480851b5c733`. There are six changes each to literals, identifier names, insertions and deletions. The source, instruction and exact target are fixed before running the model. Each round of four contains one of each type. No new function appears verbatim in the earlier supplied prompts. The cases are small Python edits from the same research project and are not a representative sample of programming tasks.

The other panels each have 24 requests from the previous studies. They use some related source functions. Keep them separate. Use identical prompts, target, seed, temperature zero, output limit and stop policy within a pair. Disable prefix caching. Process one request at a time. Run after the [length study](../vocabulary/LENGTHS.md) in the same process and warm up on a prior example. Do not send new references to the device.

## Decisions fixed in advance

Compare four routes on the Sprint 4B target with the same normal vLLM block verifier. Sprint uses an approximate four-bit output projection with 64 original-score corrections. Nothing here establishes equality to a different checkpoint or scoring method.

| Route | Proposals per verification | Draft source |
|---|---:|---|
| English | 4 | MTP with the deployed static vocabulary |
| Adapted | 8 | MTP with an input-dependent vocabulary |
| Native | 8 | Longest matching suffix up to five tokens across the prompt and accepted output |
| Weighted | 8 | Look back at up to 12 generated tokens and find the best weighted match in the prompt |

Use the four balanced orders from [engine.py](../vocabulary/engine.py). Repeat every request twice per route. Each route appears equally often at each ordinal within each panel. Do not treat the second pass as 24 more independent tasks.

The primary contrast is **Weighted versus Adapted** on the 24 new prompts. Report both the pooled elapsed time and strict successes. Count success only for a natural stop with the exact reference after stripping outer whitespace. Include all failures and capped requests in the elapsed totals. Retain changed replies and compare the generated token IDs as well. Use 10,000 paired bootstrap draws resampling whole prompts with both passes. Require less elapsed time, a positive lower limit for percentage time saved and no loss of a previously exact edit to recommend a route. Treat the other comparisons as descriptive. Report prompt-to-first-text time, output rate after the first token, and host stalls. If the mode switch is timed separately, also report the contrast with the switch included.

Check the SHA-256 of every rendered input, the order, the width and the reported number of verifications. For lookup, replay the policy on the CPU using only the prompt and already verified tokens. Require the sequence of predicted block endpoints to equal the observed cumulative token counts. For MTP, repeat the original vocabulary support audit. Any mismatch must be investigated and reported before interpreting timings.

## Intervention

The [selector](selector.py) calls the built-in GPU proposal kernel or the existing two-kernel alignment code instead of running MTP for that request. Neither can choose the returned answer. At temperature zero vLLM compares the proposed ID at each position to its target argmax and uses the target's decision at the first disagreement. The greedy branch does not require draft logits. The hook refuses nonzero temperature, a second live request, a different proposal width and relaxed verification. It is removed when the request ends, including on exceptions.

The native route is the built-in proposer inside this shared engine. It is not a separately tuned native server. The engine still reserves MTP weights and uses its request-history layout. This isolates the choice of proposer at the same target and avoids reloading model files.
