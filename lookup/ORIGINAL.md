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

## Reproduce

Use the same [host setup](../vocabulary/REPLAY.md#live-in-process-engine) as the other trials. A private staging directory on an idle GPU is required. The output directory contains the original engine's three JSON files and the half-second GPU samples.

```sh
python3 -SB lookup/stage_original.py /path/to/fresh-stage
# On the prepared GPU host, in the stage
bash scope.sh "$BASE" --width 15
```

The offline [analysis](head_results.py) reconstructs every block from the input and accepted prefix. It requires exactly one token per event and no proposed tokens for the single-token control. For native and weighted proposals it checks the request-specific draft count and every block endpoint.

These experiments build on existing work. [Prompt lookup](https://github.com/apoorvumang/prompt-lookup-decoding) retrieves tokens from the visible context. [EfficientEdit](https://arxiv.org/abs/2506.02780) reuses code segments and drafts edits. [SwitchSD](https://arxiv.org/abs/2609.20186) uses learned signals to select a draft source. Our comparison fixes the proposal route for the entire request. Its purpose is to isolate costs and output changes on this card.
