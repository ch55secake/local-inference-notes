# What does the faster output layer change?

The everyday Sprint profile uses Qwen3.5-4B AWQ. It keeps the original tied embedding for input, scores 248,320 possible next tokens using a four-bit matrix, and recomputes the highest 64 scores with the original weights. A verifier can be strict about its own scores and still disagree with the checkpoint. How often do those scores actually differ, and how much time does the approximation save?

## Plan written before the comparison

Load **one** in-process vLLM engine, including the usual Sprint plugin. The [staging script](stage_targets.py) saves a reference to the checkpoint's native projection method before the plugin replaces it. The [driver](heads.py) then selects the native or Sprint method for a whole request. Both routes call the native embedding method. All requests use the same quantized transformer body, the same multi-token predictor (MTP), the same 40,960 English draft rows plus the special tail and the same vLLM block verifier. All scoring weights are on the GPU throughout. The experiment has no relaxed verification or prefix reuse. We count actual projection calls by row count and check the request order, temperature, seeds, draft widths and accepted vocabulary.

The main comparison is **original versus Sprint at four proposals**. Use both at six as well to test for more speed in ordinary chat. Test all four settings on the [24 writing prompts](../sampling/prompts.json) and 30 short checks, each at two seeds and temperature 0.7. Use balanced rotations shifted by two positions on the second pass. On 12 new-code prompts and 24 Python edits compare just the two heads at four proposals with greedy generation. Identical prompts appeared in earlier studies. These are paired controls on known examples. We have no new random sample of user work.

The primary outcome is the difference in pooled overall token rate on the writing panel, with 10,000 paired draws by prompt. Report total time, initial delay, visible gaps, output length, cutoffs and repeated spans beside it. For the short checks and edits report both losses and recoveries. A faster rate on changed prose does not establish equal quality. We would only suggest changing the default length if the lower bound on its rate gain is positive and there are no new exact check failures or additional cutoffs.

## Comparing the scores directly

After timing, use the original projection at four proposals once on every prompt, up to 64 tokens. For the same hidden states also compute Sprint scores. This second projection has no role in sampling. Retain the argmax IDs and the total variation distance between the two softmax distributions at temperature 0.7. This is half the sum of absolute probability differences. Temperature 0.7 is a diagnostic scale even for prompts generated greedily.

The first row of the first projection call gives a clean comparison at the end of each prompt. We report it separately. Subsequent projection calls may include rows for speculative prefixes the verifier rejects, plus unused work at the end. Raw score diagnostics include those rows. They describe differences in scoring, not the probability that an entire answer will change. The probe also records each call's position and size so the replay can distinguish presented blocks from unconsumed work. No hidden states or model weights are exported.

For an additional diagnostic, retain only the first `m` rows of a call whose block delivered `m` tokens. Drop any calls beyond the last delivered block. Before using this alignment, verify that the original scorer's top token agrees with every returned ID on the greedy panels. On sampled prompts the chosen ID may differ from the highest score. All these probes follow prefixes produced by the original scorer.

## Reproduction

Use the [same Linux setup](../vocabulary/REPLAY.md#live-in-process-engine) and a fresh stage. Staging and offline replay require only Python 3.11+.

```sh
python3 -SB projection/stage_targets.py /path/to/new-stage
# In the copied stage, on the GPU host
bash scope.sh "$BASE"
```

Retain the measurement files `result.jsonl`, `prime.jsonl`, `scores.jsonl`, `experiment.json` and `samples.gpu` separately. The two projection methods share the GPU so these figures cannot measure the memory needed by an installation without Sprint.
