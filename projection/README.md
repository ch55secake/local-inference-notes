# What does the faster output layer change?

The everyday Sprint profile uses Qwen3.5-4B AWQ. It keeps the original tied embedding for input, scores 248,320 possible next tokens using a four-bit matrix, and recomputes the highest 64 scores with the original weights. A verifier can be strict about its own scores and still disagree with the checkpoint. How often do those scores actually differ, and how much time does the approximation save?

## Results

**Keep Sprint at four proposals for everyday writing on this machine.** In the same warm vLLM engine, switching the output layer raised total token rate by **20.1%** (95% interval 19.0–20.8%). All 41 writing pairs with identical token IDs finished earlier under Sprint. Seven other pairs changed, even with the same random seed. This experiment measures the cost of the shortcut. It cannot establish equal writing quality.

[Compare writing replies](../explorer.html#heads/1) · [Change the length in Sprint](../explorer.html#sprint6/1) · [Change the length with original scores](../explorer.html#tied6/1) · [What changed by prompt](changes.csv) · [Summary](summary.csv) · [Paired intervals](paired.csv)

Each row below pools 48 writing responses at a single active request. The clock runs from rendering the prompt until the last engine delivery. The rightmost column uses the separate short-check panel. "Original" describes the output matrix. The body always uses the four-bit AWQ checkpoint.

| Output scores | Proposals | Tokens | Seconds | Overall tok/s | Median first text | Natural stops | Exact short checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 4 | 25,108 | 142.69 | 176.0 | 29.3 ms | 38/48 | 36/60 |
| Sprint | 4 | 25,158 | 119.06 | **211.3** | 29.9 ms | 38/48 | 36/60 |
| Original | 6 | 24,428 | 146.17 | 167.1 | 28.5 ms | 38/48 | 38/60 |
| Sprint | 6 | 24,598 | 124.55 | 197.5 | 30.0 ms | 38/48 | 38/60 |

### Why it got faster

At four proposals, both routes delivered about 2.66 tokens per round after the first. The median interval between deliveries fell from 15.00 to 12.42 ms. Median first text barely moved. No major page fault occurred on either four-proposal writing run. The longest gap between visible chunks was 31.0 ms with the original scores and 26.1 ms with Sprint.

The [same-answer subset](cohorts.csv) took 119.47 and 99.05 seconds, a 17.1% saving. Across **all** writing replies Sprint finished sooner in 47 of 48 pairs and saved 16.6% of elapsed time. Both routes hit the same ten length limits. Restricting to the other 38 pairs still gives 170.5 and 204.0 tokens/s. These two subsets depend on what was generated.

### Where the answers changed

* In the [notebook story](../explorer.html#heads/24), the first 33 tokens matched. Sprint's story ran to 362 tokens instead of 195, so the reply took longer even though its token rate was higher.
* In the [typing lesson](../explorer.html#heads/40), the first difference came at token 983. Both replies reached the same cap, one mid-sentence.
* In the [telephone box](../explorer.html#heads/46), 74% of the original answer's 12-word windows repeated earlier text. Sprint repeated none. Both methods produced the [same looping verse](../explorer.html#heads/23) on another request and stopped naturally.

At four proposals the two routes returned identical tokens on all 60 short checks, including 24 mistakes. With six proposals, they matched one another again on all 60 and passed two more checks, one involving sorting and one arithmetic. With Sprint, **six cost 6.5% of writing throughput** (95% interval 4.1–8.5%). Length changed the sampled writing replies more often than switching projections did. For both output layers only one writing reply in 48 matched across proposal lengths. The verifier consumes different blocks of random draws.

### Same top token, different probabilities

[The 90 score probes](diagnostics.csv) used the same hidden states for both output layers. Their top choices matched on all **4,182 positions aligned with returned tokens**. The average total variation distance at temperature 0.7 was 0.00629%. Three positions exceeded 1%. The largest distance was 4.45% on the eighth token of a new-code answer.

| Rows compared | Count | Different top token | Mean distance | Maximum |
|---|---:|---:|---:|---:|
| First position of each prompt | 90 | 0 | 0.00019% | 0.00767% |
| Returned positions, including the first | 4,182 | 0 | 0.00629% | 4.45% |
| All computed rows, including unused proposals | 7,840 | 0 | 0.01447% | 4.45% |

The leading token determines a greedy choice. A sampler also depends on probabilities assigned to other tokens. These short probes followed the original path for at most 64 tokens per request. Five of the seven changed writing pairs first differed beyond that limit. We cannot use the probe average to predict a full answer's probability of changing.

All 24 greedy new-code pairs and 48 greedy edit pairs matched token for token. New-code rate rose from **187.5 to 226.2 tokens/s**, with ten answers on each route reaching their cap. Both routes got 18 of 24 edits exactly right on each pass.

### Two long waits on a warm model

[First pass vs repeat](../explorer.html#stalls/1) · [Another stall on Sprint](../explorer.html#stalls/28) · [First-text timings and counters](starts.csv) · [GPU samples](data/samples.gpu)

The first 187-token edit prompt took **19.79 seconds** to produce text with the original scorer. Its repeat took **73.5 ms**. Both returned the same correct 130-token function. The GPU reported 0% utilization on 38 of 39 readings before the slow reply began. During the full request the process incurred 111 major page faults and read 11.6 MiB from storage. The second pass had zero major faults and zero recorded storage reads. On a separate edit, Sprint's first text took 4.21 seconds, with five major faults and seven idle readings out of eight.

The counters are consistent with a host stall. They cannot identify the affected files or tell us how much a RAM upgrade would help. The experiment's process group had its own memory and storage limits. The GPU was shared with an idle service and the machine was running builds. This can also make a stall last longer. A short wait can fall between two GPU samples. Pressure counters may overlap and should never be added as independent delays.

These two waits distort a raw comparison of 67.11 versus 43.86 seconds for the edits. The interval for the overall rate change crosses zero. The 44 pairs with **no** major faults took 43.09 versus 36.32 seconds. All 44 were faster under Sprint. That subset is descriptive. The full record, including both pauses, stays in the analysis.

### Operating conditions

Engine startup took 765.0 s on this shared host. Eight warmups took 3.3 s. During the 576 timed requests, half-second samples peaked at 11,363 MiB in use on the whole card, 4,834 MiB above the initial reading. Peak temperature was 77.0 °C with no recorded thermal slowdown. The [telemetry summary](gpu.csv) excludes the subsequent score probes. In 561 of 576 timed requests the engine called the output layer once more than the number of blocks it returned. The replay includes these calls in compute counts and excludes them from delivered positions.

[Paper](../pdf/04-scoring-costs.pdf) · [Online driver](heads.py) · [Method and settings](data/experiment.json) · [Raw requests](data/result.jsonl) · [Untimed probes](data/scores.jsonl) · [Projection calls](rounds.csv)

## Plan written before the comparison

Load **one** in-process vLLM engine, including the usual Sprint plugin. The [staging script](stage_targets.py) saves a reference to the checkpoint's native projection method before the plugin replaces it. The [driver](heads.py) then selects the native or Sprint method for a whole request. Both routes call the native embedding method. All requests use the same quantized transformer body, the same multi-token predictor (MTP), the same 40,960 English draft rows plus the special tail and the same vLLM block verifier. All scoring weights are on the GPU throughout. The experiment has no relaxed verification or prefix reuse. We count actual projection calls by row count and check the request order, temperature, seeds, draft widths and accepted vocabulary.

The main comparison is **original versus Sprint at four proposals**. Use both at six as well to test for more speed in ordinary chat. Test all four settings on the [24 writing prompts](../sampling/prompts.json) and 30 short checks, each at two seeds and temperature 0.7. Use balanced rotations shifted by two positions on the second pass. On 12 new-code prompts and 24 Python edits compare just the two heads at four proposals with greedy generation. Identical prompts appeared in earlier studies. These are paired controls on known examples. We have no new random sample of user work.

The primary outcome is the difference in pooled overall token rate on the writing panel, with 10,000 paired draws by prompt. Report total time, initial delay, visible gaps, output length, cutoffs and repeated spans beside it. For the short checks and edits report both losses and recoveries. A faster rate on changed prose does not establish equal quality. We would only suggest changing the default length if the lower bound on its rate gain is positive and there are no new exact check failures or additional cutoffs.

## Comparing the scores directly

After timing, use the original projection at four proposals once on every prompt, up to 64 tokens. For the same hidden states also compute Sprint scores. This second projection has no role in sampling. Retain the argmax IDs and the total variation distance between the two softmax distributions at temperature 0.7. This is half the sum of absolute probability differences. Temperature 0.7 is a diagnostic scale even for prompts generated greedily.

The first row of the first projection call gives a clean comparison at the end of each prompt. We report it separately. Subsequent projection calls may include rows for speculative prefixes the verifier rejects, plus unused work at the end. Raw score diagnostics include those rows. They describe differences in scoring, not the probability that an entire answer will change. The probe also records each call's position and size so the replay can distinguish presented blocks from unconsumed work. No hidden states or model weights are exported.

For an additional diagnostic, retain only the first `m` rows of a call whose block delivered `m` tokens. Drop any calls beyond the last delivered block. Before using this alignment, verify that the original scorer's top token agrees with every returned ID on the greedy panels. On sampled prompts the chosen ID may differ from the highest score. All these probes follow prefixes produced by the original scorer.

## Reproduction

Run `python3 -SB projection/verify_scores.py` from the checkout to recompute the eight tables on a laptop. The replay checks every greedy probe token against its aligned top choice and checks that each repeated edit has the same input, seed and output.

To collect new data, use the [same Linux setup](../vocabulary/REPLAY.md#live-in-process-engine) and a fresh stage. Staging and offline replay require only Python 3.11+.

```sh
python3 -SB projection/stage_targets.py /path/to/new-stage
# In the copied stage, on the GPU host
bash scope.sh "$BASE"
```

Retain the measurement files `result.jsonl`, `prime.jsonl`, `scores.jsonl`, `experiment.json` and `samples.gpu` separately. The two projection methods share the GPU so these figures cannot measure the memory needed by an installation without Sprint.
