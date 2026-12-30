# Can we keep the original output projection?

This control is specified before seeing the eight-token GPU results. Prompt lookup can make draft generation cheap enough to leave the checkpoint's tied embedding and output head in place. The transformer body still uses the same quantized 4B AWQ checkpoint. A run like this says nothing about the unquantized 4B model.

## Design

Start a fresh process without the Sprint plugin. Verify that the output matrix has 248,320 rows of 2,560 two-byte elements, shares its data pointer and module with the on-device input embeddings, uses a vLLM module and has the expected vocabulary. The [launcher](stage_original.py) includes no draft weights or re-scoring code.

Keep the original target scoring and the standard greedy vLLM verifier throughout. Use 24 functions from the [copy trial](PROTOCOL.md) plus the previous 24 [function edits](../vocabulary/fresh.json). Compare the same four routes in two balanced passes. The route with zero drafts selects one-token generation inside the same engine. It still pays the overhead of a speculative scheduler and GPU allocation. That comparison does not measure an independently tuned plain server.

| Route | Proposal length | Source |
|---|---:|---|
| Single | 0 | One target decision per step |
| Weighted short | 8 | Weighted alignment against the prompt |
| Native | 15 | Standard GPU n-gram proposal |
| Weighted long | 15 | Weighted alignment against the prompt |

The primary contrast is between eight and fifteen weighted proposals on the 24 functions from the copy study. The 15-token native control isolates the effect of the alignment rule. The one-token control checks whether different verification shapes changed the actual answers. This is a follow-up on fixed tasks, with no new independent holdout. Keep all answers, report failures as well as duration and resample the two passes together by prompt. For greedy outputs, check natural completion and exact text after trimming outer whitespace. Compare token IDs separately. An agreement on these prompts cannot guarantee equivalence for future requests.

If the memory-constrained process cannot capture the 15-token graph, record the failure before trying 12 or eight. At eight the two weighted settings coincide. If a separate Sprint run is available, compare the answers across the two engines and avoid attributing a timing difference across launches to one change.

## Fifteen tokens saved another fifth

On the 24 Python functions from the copy study the **weighted 15** setting saved **22.5%** of elapsed time against weighted eight (paired 95% interval 20.3% to 24.6%). It finished earlier on all 48 paired requests. The median wait for first text remained around 115 ms. Most of the benefit came after that first token.

| Route | Overall tok/s | Streaming tok/s | Total seconds | Rounds after first | Exact |
|---|---:|---:|---:|---:|---:|
| Single | 81.9 | 84.8 | 163.29 | 13,330 | 34/48 |
| Weighted 8 | 420.9 | 518.7 | 31.72 | 1,794 | 34/48 |
| Native 15 | 538.7 | 711.1 | 24.79 | 1,190 | 34/48 |
| Weighted 15 | 543.2 | 718.4 | 24.58 | 1,178 | 34/48 |

These are pooled rates for **one request at a time**. Each pass covered 24 different functions. Streaming excludes the initial wait. All three copy settings produced the same 13,354 generated IDs in aggregate and in every matched pair. The [round counts](head_rounds.csv) include one decision per token after the first in the single-token control. That control retains scheduling and allocation overhead.

### What changed at token 183?

[Inspect the first difference](../explorer.html#single/2/183) on a request to rename `package` to `target_pkg` and `init` to `init_file`. Both the single-token and copied versions renamed `dest` instead of `package`. At token 183, single-token generation continued `init` with `_file`. The copy routes kept `init` unchanged. Both answers failed. This one prompt accounts for both mismatching runs among the 48 comparisons to single-token generation on this panel.

There was no relaxed acceptance. Changing how many positions we score together can change a greedy answer in a finite-precision implementation. The traces contain no competing logits, so they cannot identify the cause here. The [stability table](head_stability.csv) records the first differing token, including its one-based position within the output block. It also checks the two repeats of each setting. The [target comparison](head_targets.csv) checks the same prompts against Sprint in a separate launch.

[Time by route](head_summary.csv) · [Paired differences](head_paired.csv) · [Where the time went](head_factors.csv) · [GPU samples](head_gpu.csv) · [Raw data](original/)

## Repeatability and cost

All 192 pairs comparing one pass with its repeat had identical IDs. All 288 copy requests over both panels reproduced the corresponding Sprint answers exactly. On the other 24 Python functions the 15-token weighted setting saved 22.7% against weighted eight (interval 20.2% to 25.0%). All routes passed 18 of 24 edits on each pass. The comparison to native lookup at 15 was mixed. Weighted lookup saved an estimated 0.8% on the primary panel (interval −4.7% to 5.7%) and 5.6% on the other (0.9% to 10.1%).

The [startup record](original/experiment.json) includes 1,186.5 seconds to load on the shared host and 3.3 seconds of warmup. Loading includes two manual pauses totaling about 160 seconds while other builds needed memory. No requests were running during either pause. The four routes then shared one engine with the checkpoint resident in VRAM. The terminal process is separate from the regular HTTP service, which remained loaded. Card-wide usage rose from 6,529 to 11,371 MiB. Half-second samples reached 77.25 °C with no software thermal slowdown recorded. The largest observed gap in visible output was below 48 ms. Run time includes two cooling pauses between groups, excluded from request latencies.

## Reproduce

Use the same [host setup](../vocabulary/REPLAY.md#live-in-process-engine) as the other trials. A private staging directory on an idle GPU is required. The output directory contains the original engine's three JSON files and the half-second GPU samples.

```sh
python3 -SB lookup/stage_original.py /path/to/fresh-stage
# On the prepared GPU host, in the stage
bash scope.sh "$BASE" --width 15
```

To rerun the analysis on the included traces, use the repository root.

```sh
python3 -SB lookup/head_results.py --compare lookup/data
python3 -SB lookup/factors.py --original
python3 -SB lookup/stability.py
```

The offline [analysis](head_results.py) reconstructs every block from the input and accepted prefix. It requires exactly one token per event and no proposed tokens for the single-token control. For native and weighted proposals it checks the request-specific draft count and every block endpoint.

These experiments build on existing work. [Prompt lookup](https://github.com/apoorvumang/prompt-lookup-decoding) retrieves tokens from the visible context. [EfficientEdit](https://arxiv.org/abs/2506.02780) reuses code segments and drafts edits. [SwitchSD](https://arxiv.org/abs/2609.20186) uses learned signals to select a draft source. Our comparison fixes the proposal route for the entire request. Its purpose is to isolate costs and output changes on this card.
