# Copying dense KV pages through a transposed view

**Reproduced on vLLM 0.36.0**, Qwen3.5-4B AWQ, one active sequence, RTX 3060 12 GiB. The issue is in the planning of copy-on-write operations for some tensor views. The reproduction below runs without any model. It targets the installed version. We have not established whether other versions or backends encounter it.

## What the worker does

When two prompts share a prefix that ends part way through a page, a worker may need to copy the page before it can write the rest. In `vllm/v1/worker/utils.py`, `copy_kv_cache_blocks_inplace` has a fast path for complete storage. If that path cannot be used, `_block_copy_runs` finds the largest contiguous suffix in the logical shape of each view. A page can be physically dense even if its logical axes split that suffix.

One observed BF16 attention page, omitting singleton axes, had this layout in elements.

| Axis | Heads | Positions | Channels |
|---|---:|---:|---:|
| Length | 4 | 576 | 512 |
| Stride | 512 | 2,048 | 1 |

The innermost 512 elements form a continuous run. The next logical axis has stride 2,048, so the original planner stops there. It produces 2,304 runs per page, each covering 1,024 bytes. Visiting positions, then heads, then channels covers precisely the same 2,359,296 bytes in one run. No data transpose is needed.

In our [first BF16 copy](data/copies/first.json), **nine attention views and eight recurrent views** each had four block pairs. The original plan contained 82,976 runs. One dimension of the grid is the number of runs. The second is the number of tiles in the longest run across all views. At 4,096 eight-byte words per tile, that produced 5,808,320 Triton programs, only 85,184 of which contained any payload. Enumerating dense views in memory order took 68 runs and 4,896 programs, including 4,832 with payload. These are launch counts derived from the captured shapes and planner. They do not predict the overall speed ratio.

The [8-bit attention layout](data/copies8/first.json) had 1,152 positions, four heads and 520 bytes per head. That produced 165,920 runs in the original planner. The same stride check reduced it to 68. This measurement concerns the KV cache only. The model weights remain AWQ in both deployments.

## Reproduce without a model

Run in the CUDA environment used by vLLM 0.36.0 on an otherwise idle GPU, from the repository root.

```bash
python -B midrange/copy_trial.py midrange/data/{copies,copies8}/first.json
```

The two JSON inputs specify only shapes, strides, sizes and counts. The [script](copy_trial.py) creates fresh data and exercises the real vLLM entry point. A guard tail places the synthetic storage on the view path. We deliberately use independent allocations and disjoint destinations. An address comparison checks the exact mapping after joining adjacent intervals. A separate tensor assignment is the oracle for a byte comparison of every buffer, including source pages, guards and unused space. The control applies the physical axis order before both timed calls.

## Isolated timings

Both planners used the installed vLLM kernel. These are medians of 15 wall-clock times per path with the device synchronized. The control gives both paths already ordered metadata for the same buffers.

| Layout | Payload | Original | In memory order | Median paired saving |
|---|---:|---:|---:|---:|
| BF16 as observed | 150.5 MiB | 69.19 ms | 1.78 ms | 67.52 ms |
| BF16 control | 150.5 MiB | 1.40 ms | 1.48 ms | −0.08 ms |
| INT8 as observed | 151.8 MiB | 137.50 ms | 1.80 ms | 135.87 ms |
| INT8 control | 151.8 MiB | 1.37 ms | 1.44 ms | −0.07 ms |

The planners produced identical address mappings and matched the independent assignment on all four layouts. The extra order check was slightly slower in both controls. The timings describe a single worker copy of four block pairs. [Geometry and results](tables/page-copy/copy_plan.csv) · [All 60 trials](data/copies/plan.check)

Across two separate service comparisons, **770 of 770** replies, termination reasons, output token counts and prefix hit lengths matched within precision. For short suffixes of at most 128 tokens with an equal nonzero partial-page hit, all 144 BF16 and all 150 INT8 requests got earlier first text. Median paired savings were 65.8 and 135.2 ms. Original and revised services ran at different times. Other classes had smaller gains or regressions, so these differences alone cannot isolate the copy cost.

## Holding the worker and suffix length fixed

In the [within-worker comparison](tables/page-copy/within.csv), each pair repeats an identical prompt on a single worker with the choice of planner randomized and balanced. Every request shown here has 32 new tokens. We counted the runs on the live worker. A hit on a whole page is the negative control. The 36 pairs per condition repeat three prompts 12 times each.

For BF16 the original planner produced 82,976 runs on each partial hit. The revised planner produced 68. All 36 partial hits started sooner, with a median paired saving of 66.05 ms. On the whole-page hits neither path copied anything. The median paired difference in prefill was under 0.01 ms. All 72 pairs had identical correct replies.

On INT8 the run counts were 165,920 and 68. All 36 partial hits started sooner, with a median paired saving of 134.88 ms. Whole-page hits generated zero runs. Their median paired difference in prefill was 0.06 ms. All 72 INT8 pairs produced identical correct replies.

| Cache | Prefix ends | Pairs | Median first text before | After | Median saving within a pair |
|---|---|---:|---:|---:|---:|
| BF16 | Inside page | 36 | 117.51 ms | 51.54 ms | 66.05 ms |
| BF16 | At boundary | 36 | 52.15 ms | 51.27 ms | 0.22 ms |
| INT8 | Inside page | 36 | 190.03 ms | 55.38 ms | 134.88 ms |
| INT8 | At boundary | 36 | 56.06 ms | 56.33 ms | 0.12 ms |

[Raw paired observations](tables/page-copy/within_pairs.csv) · [Trial design](PROTOCOL.md#randomized-request-pairs)

## How to limit the change

[page_copy.py](page_copy.py) wraps the planner only in a private worker. It keeps the scheduler block axis fixed. It requires positive dimensions and strides, a block pitch at least as large as the page, and a dense, nonoverlapping permutation of the inner axes. It returns the original view for unsupported layouts. A call to `permute` only changes the metadata. All copies still pass through vLLM's existing IDs, source and destination checks, transfer of the plan and kernel. There is no change to precision, page hashing, reference counting or the attention kernels.

[CPU tests](test_midrange.py) cover inner-axis permutations, singleton axes, padded block strides, holes and overlaps. [Hardware protocol](PROTOCOL.md#copy-on-write) · [Per-request comparison](tables/page-copy/copy_pairs.csv) · [Latency by page position](tables/page-copy/copy_summary.csv) · [Isolated copy trials](tables/page-copy/copy_plan.csv)
