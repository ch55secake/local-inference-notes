# Can a smaller draft vocabulary help this card?

Recorded on 30 December 2026 before testing any new draft vocabulary on the GPU. This follows a preliminary [coverage comparison](../rtx3060/qwen35/coverage/results.csv). That comparison already showed stronger code coverage with the HyperQwen IDs and slightly lower coverage of most essays. The saved prompts are discovery material. Reserve new prompts for a performance check.

## Constraints

* Keep Qwen3.5-4B AWQ, vLLM 0.36.0, the existing Sprint target head with 64 original-weight scores, and the block verifier fixed. Restriction applies to MTP proposals only. Report approximation relative to the full checkpoint separately.
* Test one request at a time with prefix caching off. Keep the original four-draft setting for prose and new code. Test six on returned Python functions as a secondary question. Exclude relaxed verification from the new experiments.
* Preserve the current chat installation and active CI workers. No downloads of model weights or SSD offload. Only run on available hardware. Keep startup, preparation and warm measurements separate. If a resource limit prevents an experiment, report the limit and publish only the evidence actually collected.

## Design

1. Measure token membership on the archived four-draft replies using the pinned Qwen3.5 tokenizer. Fit frequency counts only to earlier contrast, small edit and fiction material. Use disjoint input prompts for evaluation. Compare the current English list with the 40,960 IDs distributed by HyperQwen, a mixed ranking and a version reserving at most 256 slots for input tokens. Also screen smaller lists. Keep the 288 special tokens in every condition. Report both misses and an optimistic count of verification steps, which assumes every allowed token could be predicted correctly.
2. If an isolated engine fits, compare two or more draft choices while holding the target fixed. Inspect normal-verification counters, the exact greedy responses and the early text delay. Compare matched prompts in balanced order, keep uncapped and length-limited responses separate and flag stalls. Measure a static build separately if a dynamic prototype adds material overhead.
3. Use fresh English and coding prompts to challenge the selected setting. Report the number of completions, exact checks and output changes. Pool token counts over wall time, with paired resampling over prompts for the main contrast. Savings on sampled requests are only meaningful alongside lengths and quality. Check that any gain holds for the same text under greedy decoding.
4. A different experiment can use the already-running server without modifying its weights. Report any such measurements separately from draft-vocabulary results. Changes to chat instructions, output formats or stopping conditions must remain visible in the results.

## Decision

Keep the current default unless a replacement has a reproducible speed benefit at matched verification and does not reduce observed reliability. Distinguish a faster token stream, an earlier first word and an earlier correct result. A shorter answer alone does not demonstrate a faster decoder. No source code, UI, deployment or public release changes are implied by a positive result.
