# Can the drafter be calibrated for ordinary chat?

[Calibration code](sampler_trial.py) · [Held-out messages](prompts.json) · [Replay and analysis](assess.py)

The earlier [vocabulary experiment](../vocabulary/README.md) changed 22 of 24 sampled replies and produced an inconclusive timing difference. This follow-up keeps the target temperature at 0.7 and uses the deployed English proposal vocabulary with four drafts. It changes only the temperature used to sample *proposals*. The block verifier uses the same draft temperature as the proposer. No relaxed verification is enabled. Different accepted blocks can still change the particular answer generated with a fixed seed.

## Design before measurement

We use a two-stage comparison. First, try four proposal scales on the 30 earlier everyday prompts with a 1,024-token limit. The available draft temperatures are 0.35, 0.455, 0.56 and 0.7. The normal setting is 0.56, which is 0.8 times the target temperature. For every request the driver records the actual temperatures written to vLLM's separate buffers.

The candidate is the **best non-default** scale by total tokens after prefill divided by total verification rounds in this pilot, with ties favoring proximity to 0.8. Always retain the normal setting, even if it wins the pilot. The [driver](sampler_trial.py) writes the candidate and a hash of the pilot data before reading any confirmation output.

Compare the selected alternative against normal on [24 new messages](prompts.json) and 30 earlier [short checks](../rtx3060/qwen35/stride/data/checks.jsonl). Each pair uses the same prompt, seed and limits. Repeat with a second seed, reversing the within-pair order. The writing prompts span six categories and permit 1,024 tokens. The exact checks permit 96 and use the previous text or JSON reference. They are a guard against obvious regressions on short tasks and cannot measure open-ended prose quality.

The primary outcome is the change in **pooled overall token rate** on the 24 new prompts, with paired 95% bootstrap intervals clustered by prompt. Also compare streaming, first text, total duration, reply equality, early cutoffs, repeated 12-word spans and exact checks. A shorter answer can finish sooner without higher throughput. A faster rate on a looping answer can be useless. If the rate interval includes zero, retain the normal temperature. Any loss of exact checks, increase in capped responses, evidence of repetition or other output regression must be shown with the rate.

## Reproduce

The standard library is sufficient to replay the design from the root of this repository. The optional tokenizer rebuild uses the [pinned metadata](../vocabulary/REPLAY.md#laptop-replay).

```sh
python3 -SB sampling/writing.py
(cd sampling && python3 -SB -m unittest test_sampling)
python3 -SB sampling/assess.py
```

Pass `--sampling` to `python3 -SB lookup/stage_lookup.py /path/to/fresh-stage` for this optional third phase of the [combined GPU experiment](../lookup/README.md#reproduce). Run only on the [prepared Linux host](../vocabulary/REPLAY.md#live-in-process-engine). Each request requires a single idle in-process engine. The program resets the scale between requests and refuses to run with a copy hook or relaxed verifier active. No settings persist in the installed server.

## Results

**Keep the 0.8 multiplier.** The default won the pilot. The best alternative, 0.65, also lost on the held-out requests. Every writing reply changed with the new multiplier despite pairing seeds and keeping the target temperature fixed.

| Pilot scale | Draft temperature | Tokens per round after prefill | Overall tok/s |
|---|---:|---:|---:|
| 0.50 | 0.350 | 2.424 | 190.0 |
| 0.65 | 0.455 | 2.487 | 195.9 |
| 0.80 | 0.560 | 2.558 | 201.7 |
| 1.00 | 0.700 | 2.474 | 194.7 |

| Confirmation on 24 messages with two seeds | Default | Alternative |
|---|---:|---:|
| Overall tok/s | 211.5 | 206.8 |
| Streaming tok/s | 213.8 | 209.2 |
| Median first text | 28.4 ms | 28.6 ms |
| Total elapsed | 118.95 s | 115.41 s |
| Tokens | 25,158 | 23,870 |
| Natural stops | 38/48 | 39/48 |
| Replies above 10% repeated 12-word spans | 2/48 | 1/48 |
| Short checks exact, separate panel | 36/60 | 36/60 |

The alternative produced 1,288 fewer tokens, so its lower total duration is misleading. Its overall rate fell **2.21%** (95% paired interval −4.02 to −0.38%). It finished sooner in 24 of 48 pairs. In the 37 pairs where both replies stopped naturally, the default and alternative delivered 202.3 and 199.1 tok/s. The short checks changed six replies but no pass decisions. The wording and factual quality of the writing remain ungraded.

The [creative prompt](../explorer.html#proposals/23) accounts for all three highly repetitive answers. Dropping both seeds for that prompt left rates of 208.5 and 205.1 tok/s. The [card monitor](gpu.csv) had one gap of 19.82 seconds overlapping the first pair on message 15. The application recorded every token event. Excluding that prompt at both seeds left 210.9 and 206.3 tok/s. These checks were added after seeing the results. Host load was variable and the study cannot exclude smaller improvements on other requests.

[Compare replies](../explorer.html#proposals/1) · [All requests](data/result.jsonl) · [Pilot digest](data/experiment.json) · [Rates](summary.csv) · [Paired intervals](paired.csv) · [Subsets](cohorts.csv) · [Repetition by reply](repetition.csv)
