# General vLLM / Serving Findings

[Project home](README.md) · [Papers](paper/README.md) · [Trial protocols](midrange/PROTOCOL.md) · [Client builds](midrange/VARIANTS.md)

A high cache-hit rate can hide a slow page copy. A recent state can be too new to reuse. A draft model can see an identifier and still be unable to propose it. The following four tests isolate where the work goes.

We observed these effects on **one RTX 3060, Qwen3.5-4B AWQ and vLLM 0.36.0**, one sequence at a time. Only the first reproduction calls the installed vLLM copy path without a model. The checkpoint experiments study our own priority policies. The draft result requires a restricted proposal vocabulary. Treat the mechanisms as hypotheses to test on other versions, models and accelerators. We did not measure H100 or B200 hardware.

| Symptom | Inspect first | Useful control |
|---|---|---|
| A short follow-up stalls despite a large prefix hit | [Copy layout](#1-copy-dense-pages-in-memory-order) | End the hit exactly on a page boundary |
| A returning chat rereads the whole file | [Rendered token prefix](#2-save-a-state-the-next-turn-can-use) | Compare identical incoming token IDs |
| An earlier change loses far more cache than expected | [Recurrent-state eviction](#3-keep-older-states-available-for-edits) | Move the edit across the previous hit |
| A drafter repeatedly stops at identifiers | [Draft vocabulary coverage](#4-reserve-draft-rows-for-prompt-tokens) | Keep the list length, verifier and proposal count fixed |

Run `python3 -SB scripts/check_findings.py` from the checkout to check the published comparisons against the saved data. This step runs on a CPU. A new timing measurement needs the corresponding serving environment.

## 1. Copy dense pages in memory order

**82,976 → 68 contiguous runs.** On the BF16 service, the `65536-harbour` follow-up reached first text in **165 → 98 ms**. The two workers reused the same 65,472 tokens. All 30 replies in that workload matched. This is a request latency example, distinct from the isolated kernel measurements below.

### Why it happens

When the shared prefix ends partway through a page, the worker can need a private copy before writing new positions. In the observed view path, `_block_copy_runs` in `vllm/v1/worker/utils.py` looks for a contiguous suffix in logical axis order. The page was dense in storage, but the axes appeared in a different order.

| BF16 page, singleton axes omitted | Heads | Positions | Channels |
|---|---:|---:|---:|
| Length | 4 | 576 | 512 |
| Stride in elements | 512 | 2,048 | 1 |

A logical scan stops at 512 channels and plans 4 × 576 runs for each attention page. Visiting positions, heads and channels in memory order covers all 2,359,296 bytes in one run. The captured call involved nine attention views and eight recurrent views with four block pairs each. Under the new plan, 17 × 4 gives 68 runs. The payload stays the same.

The [wrapper](midrange/page_copy.py) keeps the block axis fixed and permutes only the view metadata. It checks density, block pitch and non-overlap. Unsupported layouts take the original path. The worker still performs its normal block validation and copy.

### Reproduce without model weights

On an idle CUDA host with the measured vLLM build, run from the checkout in that Python environment.

```sh
python -B midrange/copy_trial.py midrange/data/copies/first.json midrange/data/copies8/first.json
```

The [script](midrange/copy_trial.py) constructs synthetic tensors from shapes and strides. It compares address mappings and checks the resulting bytes against an independent assignment, including guards and unused storage. The isolated median BF16 time fell from 69.19 to 1.78 ms across 15 timings per path. With the views ordered already, the same check cost 1.48 ms versus 1.40 ms originally.

A second experiment randomly interleaved the two paths on **one worker** with a fixed 32-token suffix. All 36 partial-page pairs showed text sooner, with a median paired saving of 66.05 ms. The 36 page-aligned pairs copied nothing and saved a median of 0.22 ms. All 72 BF16 pairs returned identical correct answers. Repeat both controls before attributing a latency change to the planner.

### Upstream review

We also tested the worker changes from [vLLM #73850](https://github.com/vllm-project/vllm/pull/73850) at `6bf1a82` on the same card. The [review and short reproducer](https://github.com/vllm-project/vllm/pull/73850#issuecomment-8292215270) cover a separate test with generated data. When every view was empty, the CUDA caller tried to take the maximum of an empty list of runs. We saw this in a synthetic test only. The timings above use our local wrapper.

[Full reproduction notes](midrange/PAGE_COPY.md) · [Per-request results](midrange/tables/page-copy/copy_pairs.csv) · [Isolated copies](midrange/tables/page-copy/copy_plan.csv) · [Within-worker pairs](midrange/tables/page-copy/within_pairs.csv) · [Paper 06](pdf/06-changing-files.pdf)

## 2. Save a state the next turn can use

**36.49 s → 801 ms to first text on turn 33.** Our initial policy promoted the latest aligned state in a conversation. Qwen’s template removed a four-token empty thinking marker when it rendered the next turn. The state selected for one chat lay two tokens beyond what survived.

| Log B, turns 28 and 33 | Token position |
|---|---:|
| Earlier prompt ends | 69,954 |
| State selected by the original policy | 69,952 |
| Last token count shared by both prompts | 69,950 |
| Last 64-token boundary inside the prefix | 69,888 |
| Earlier state found by the revised policy | 68,992 |

The worker correctly rejected the mismatched state. Without another usable state the request started from zero. We changed our priority search to start before the verified trailing marker. The nearest eligible boundary had no stored state, so the worker found an earlier one. It reused 68,992 of 70,008 input tokens. The cache still checked the actual prefix.

**What to measure.** Render both turns with the production template and compare token IDs until the first difference. Log the selected state, the last aligned boundary within that prefix and the actual hit. Preserve the fallback when the marker is absent. A missing checkpoint and a rejected checkpoint are different failure modes.

Turn 33 had identical input IDs across runs. Both answers contained 896 tokens, but the text changed. The median wait over 32 returns rose from 168.5 to 174.5 ms. The gain came from preventing one long stall. This example motivated the change. A [separate test with controlled alignments](midrange/PROTOCOL.md#two-new-logs-with-controlled-alignments) deliberately emphasized the boundary case.

[Token positions and digests](midrange/tables/growing-chats/marker_tokens.csv) · [Paired turns](midrange/tables/growing-chats/marker_pairs.csv) · [Fixed-history replay](midrange/tables/growing-chats/fixed_summary.csv) · [Paper 09](pdf/09-chat-checkpoints.pdf)

## 3. Keep older states available for edits

**34.09 s → 7.85 s on revision 11.** In a hybrid attention and recurrent model, reusing a prefix requires both the attention pages and the corresponding recurrent state. A document can remain active while its earlier states move toward the front of the least-recently-used (LRU) eviction queue.

Revision 10 reused 56,448 tokens. The next change began about 32 tokens earlier. The latest state was now beyond the reusable prefix. One worker reused zero tokens. The worker that refreshed predecessor priority found a hit at 54,144. Across all 12 revisions, complete replies took **70.57 → 44.39 seconds** after the initial read. Both workers returned exactly the same text, including one wrong ticket.

The [selective rule](midrange/refresh.py) updates the priority of completed, inactive predecessors only when the hit ends on a 576-token boundary. It balances every temporary reference with a release and checks that the number of free blocks stays constant. Refreshing every hit had previously displaced a useful later state. We inferred eviction from the implementation and the observed hits. We did not trace every allocation.

**How to test it.** Use a single cache namespace and move edits progressively toward the start of a document. Record the last shared token, the matched recurrent position, earlier eligible states and the attention pages still present. Repeat with a fresh namespace to check wrong answers separately. The later [final prefill refresh](midrange/PROTOCOL.md#refreshing-a-prefix-at-the-last-prefill-step) addresses switching between two files in a separate experiment.

[Original trace](midrange/data/seven/edits.trace) · [Selective refresh](midrange/data/aligned/edits.trace) · [Failed broad refresh](midrange/data/retained/partial.txt) · [Paper 06, §3](pdf/06-changing-files.pdf)

## 4. Reserve draft rows for prompt tokens

**19.3% less elapsed time with the same 5,194 output token IDs.** A restricted drafter cannot propose a token that has no row in its output vocabulary. On edits, the source already contains many of the identifiers that will reappear. A missing token forces a verification boundary even when the next span is easy to copy.

We kept the verifier, the four-proposal limit and the 40,960 ordinary rows fixed. We reserved up to 256 rows (0.625%) for missing prompt IDs, ranked by frequency then first appearance. Unused slots retained entries from the original English list. The draft projection stayed the same size. The recorded edits introduced **8 to 36 new IDs per prompt**, with a median of 20. The 256 slots were the budget.

| 24 fresh Python edits | Fixed English list | English with prompt rows |
|---|---:|---:|
| Missing output token occurrences | 661 | 11 |
| Verification rounds | 1,396 | 1,085 |
| Total elapsed | 19.783 s | 15.965 s |
| Exact edits | 18/24 | 18/24 |

All 24 completed sooner. The paired 95% bootstrap interval for total time saved was 16.9–21.9%. The same six mistakes survived. Identical output here refers to these greedy edits with the same approximate verifier. On 12 new code-generation prompts the same intervention saved just 1.1%.

**How to test it.** Count missing IDs against the actual rendered prompt, hold the target scorer and list length fixed, and compare output IDs and finish reasons before comparing time. The separate 19.7% result also changed the underlying ranking.

[Coverage and rounds](vocabulary/observed.csv) · [Paired timings](vocabulary/paired.csv) · [Replay instructions](vocabulary/REPLAY.md) · [Paper 01](pdf/01-prompt-vocabulary.pdf)
