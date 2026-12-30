# How much does one parallel draft projection cost?

[DFlash](https://arxiv.org/abs/2602.06036) proposes a block in one draft forward pass. The original study in this repository uses an autoregressive multi-token predictor. A list of probable tokens can still matter for a parallel drafter. The full output matrix of this checkpoint has 248,320 rows by 2,560 columns. At two bytes per entry that is 1,271,398,400 bytes. Computing several rows of logits together can reuse the same weights.

## Protocol

This experiment keeps the checkpoint's original tied output matrix for verification, including the scoring of every proposed token. The transformer body uses the same [quantized Qwen3.5-4B checkpoint](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit/tree/d3e78b50c727b1f34802f440ca84b25781625352). It tests a separately quantized [DFlash draft](https://huggingface.co/blake-lucas/Qwen3.5-4B-DFlash-W4A16-MSE-G32-BF16-QKV/tree/81fa9f91aac86fb7e83802824ba882c5f579b003). Its model card reports a different card and concurrency. None of those published rates are used here.

Only the proposal projection changes. In the full condition the draft uses the original tied head. In the compact condition the draft projects 40,960 output-ranked ordinary rows with a four-bit Marlin kernel and scores the final 288 entries using their original weights. Edit prompts also use up to 256 rows for tokens in the input. See the [ranking and license notes](../vocabulary/vendor/README.md). Each path increments a separate device counter once per call. The [replay](replay.py) rejects rows that used the wrong projection. It checks every compact block against the available proposal IDs.

[The loader](layers.py) defers construction of two temporary vocabulary layers that would be discarded after weight loading. It requires a draft that ships neither matrix and checks that vLLM has bound the correct on-device target objects. It prepares two sets of draft graphs inside the usual graph capture. Selection is between requests. The two arms use the same weights for the draft body and the same target. Both use block verification, temperature scale 0.8, a 1,536-token context, no prefix caching and a single live request.

The primary outcome is the change in pooled overall token rate on [24 ordinary messages](../sampling/prompts.json). Compare paired requests at two seeds per prompt and resample by prompt. Retain the total elapsed time, first-text delay, text equality, natural stops, repetition and short exact checks. Different texts can have different utility. The secondary panels cover 12 new coding prompts, 12 earlier functions, 24 edits and 30 short checks. Match input hashes exactly. Greedy comparisons repeat the same seed and reverse order. All 408 measured requests are separate from the six warmups.

We initially request seven proposals, so a full verification step can deliver eight tokens. If memory limits prevent that setting, record the failure before testing a shorter block. A useful improvement requires an interval above zero, no loss of exact checks, no increase in incomplete replies and an inspection of any material change in repetition. Cross-engine comparisons are descriptive.

## Results

**The smaller projection raised writing throughput by 19.2% and missed the deployment criterion.** The paired 95% interval for the rate gain was 17.3% to 21.0%. But the smaller projection hit the output cap on nine of 48 writing requests, up from seven. Only three pairs had identical answers. See [the second typing plan](../explorer.html#parallel/40) and [the second code explanation](../explorer.html#parallel/42). Both extra cutoffs came in the second pass.

The 24 prompts at two seeds took **160.79 s** for the full draft projection and **135.31 s** for the compact one. Total output rose slightly, from 23,220 to 23,292 tokens. In 42 of 48 pairs the compact run finished earlier. The median first text took about 30 ms in both. Among the 39 pairs where both answers stopped naturally, the pooled rates were 135.6 and 160.0 tok/s. That subset is selected after generation. Repeated 12-word spans accounted for 0.25% and 0.22% of windows respectively. These counts cannot judge coherence or correctness.

| Panel | Pairs | Overall tok/s, full → compact | Same IDs | Natural stops, full → compact |
|---|---:|---:|---:|---:|
| Ordinary writing | 48 | 144.4 → 172.1 | 3 | 41 → 39 |
| New code | 24 | 224.8 → 256.6 | 24 | 14 → 14 |
| Earlier functions | 24 | 274.3 → 310.9 | 24 | 22 → 22 |
| Python edits | 48 | 308.9 → 366.5 | 48 | 48 → 48 |
| Short checks | 60 | 123.4 → 118.0 | 57 | 60 → 60 |

**Where it worked.** The outputs on all 96 greedy pairs matched token for token. The model returned 18 of the 24 edits exactly on each pass in both settings. On new code, two passes through 12 prompts took 85.35 s and 74.75 s. Ten replies reached the limit in each setting. One answer repeated nearly half its 12-word windows. The time saving applies to those same imperfect answers.

**Where it struggled.** On short checks, 36 of 60 passed in both settings with no individual gains or losses. The rate difference was inconclusive. Mean delivery fell from 3.16 to 2.44 tokens per round after the first token. Spending about 3.6 ms less per round could not compensate for going from 223 to 289 rounds. In contrast, writing needed only 195 extra rounds over the original 8,044. Mean round duration there fell from 19.79 to 16.23 ms.

## System costs

Seven proposals fit. The 408 timed requests followed six warmups. The [launch](data/experiment.json) took 896.5 s, including a 68 s pause of the parent process during model discovery under host memory pressure. Warmup took 4.8 s. The original HTTP service remained resident. Sampled GPU memory rose from 6,529 to 11,731 MiB, and the peak temperature was 76.84 °C with no software thermal slowdown reported. The temporary 470 MiB draft stayed on the Linux host and was removed after measurement.

The longest first-text waits were on the first edit. The full version took 1,847 ms with 33 major faults and the compact one took 992 ms with 21. The compact setting saved 15.7% for all edits and 14.9% after removing four affected pairs. No interval between visible text events exceeded 48 ms on any panel.

The [separate Sprint run](../sampling/README.md#results) generated 211.5 tok/s on the same writing prompts. That engine also changes the target scorer and uses a different proposal model. This observation gives us no reason to switch the existing chat service to DFlash.

[Every request](data/) · [Summary](summary.csv) · [Paired intervals](paired.csv) · [Subsets](cohorts.csv) · [Projection calls](rounds.csv) · [GPU readings](gpu.csv)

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
