# How much does one parallel draft projection cost?

[DFlash](https://arxiv.org/abs/2602.06036) proposes a block in one draft forward pass. The original study in this repository uses an autoregressive multi-token predictor. A list of probable tokens can still matter for a parallel drafter. The full output matrix of this checkpoint has 248,320 rows by 2,560 columns. At two bytes per entry that is 1,271,398,400 bytes. Computing several rows of logits together can reuse the same weights.

## Protocol

This experiment keeps the checkpoint's original tied output matrix for verification, including the scoring of every proposed token. The transformer body uses the same [quantized Qwen3.5-4B checkpoint](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit/tree/d3e78b50c727b1f34802f440ca84b25781625352). It tests a separately quantized [DFlash draft](https://huggingface.co/blake-lucas/Qwen3.5-4B-DFlash-W4A16-MSE-G32-BF16-QKV/tree/81fa9f91aac86fb7e83802824ba882c5f579b003). Its model card reports a different card and concurrency. None of those published rates are used here.

Only the proposal projection changes. In the full condition the draft uses the original tied head. In the compact condition the draft projects 40,960 output-ranked ordinary rows with a four-bit Marlin kernel and scores the final 288 entries using their original weights. Edit prompts also use up to 256 rows for tokens in the input. See the [ranking and license notes](../vocabulary/vendor/README.md). Each path increments a separate device counter once per call. The [replay](replay.py) rejects rows that used the wrong projection. It checks every compact block against the available proposal IDs.

[The loader](layers.py) defers construction of two temporary vocabulary layers that would be discarded after weight loading. It requires a draft that ships neither matrix and checks that vLLM has bound the correct on-device target objects. It prepares two sets of draft graphs inside the usual graph capture. Selection is between requests. The two arms use the same weights for the draft body and the same target. Both use block verification, temperature scale 0.8, a 1,536-token context, no prefix caching and a single live request.

The primary outcome is the change in pooled overall token rate on [24 ordinary messages](../sampling/prompts.json). Compare paired requests at two seeds per prompt and resample by prompt. Retain the total elapsed time, first-text delay, text equality, natural stops, repetition and short exact checks. Different texts can have different utility. The secondary panels cover 12 new coding prompts, 12 earlier functions, 24 edits and 30 short checks. Match input hashes exactly. Greedy comparisons repeat the same seed and reverse order. All 408 measured requests are separate from the six warmups.

We initially request seven proposals, so a full verification step can deliver eight tokens. If memory limits prevent that setting, record the failure before testing a shorter block. A useful improvement requires an interval above zero, no loss of exact checks, no increase in incomplete replies and an inspection of any material change in repetition. Cross-engine comparisons are descriptive.

## Reproduction

Use the [same prepared Linux host](../vocabulary/REPLAY.md#live-in-process-engine). Keep the draft and model on that host. The laptop stage contains source, ID lists, credits and synthetic prompts only.

```sh
python3 -SB dflash/prepare.py /path/to/new-stage
```

From the copied stage on the GPU host, choose a fresh absolute path outside Git for `DRAFT`. The optional [fetch tool](fetch.py) retrieves only the public configuration and Safetensors file at the revision above, 492,593,436 bytes in total. It checks pinned lengths and SHA-256 digests. This step needs network access. It does not fetch remote Python, use a Hub token or start a hosted job. The benchmark itself operates offline and disables remote code.

```sh
python3 -SB fetch.py "$DRAFT"
bash scope.sh "$BASE" --width 7 --draft "$DRAFT"
```

Transfer only `experiment.json`, `result.jsonl`, `prime.jsonl` and `samples.gpu` to `dflash/data` for replay with `python3 -SB dflash/replay.py`. The public draft's [model card](https://huggingface.co/blake-lucas/Qwen3.5-4B-DFlash-W4A16-MSE-G32-BF16-QKV) and the [original DFlash project](https://github.com/z-lab/dflash) describe the separate weights. No weights are included in this repository.
