# How quickly can Rake write everyday messages?

The 12 GiB RTX 3060 running vLLM and Qwen3-4B-Instruct-2507 produced a median **146 tokens per second** at temperature 0.7. Measured from request through the last event, the 24 English replies averaged about **103 words per second**. First visible text arrived after a median of **50 ms**. The server had already started and the client was running on Rake.

Use `bash quick.sh generate demo` from `$HOME/qwen3` on Rake for this configuration. It runs the existing 4-bit model with the small compressed EAGLE-3 draft. The server listens on loopback. To stop it from the same directory in another shell, use `bash stop.sh demo`.

[Prompts](prompts.json) · [Run the tests](REPLAY.md) · [Group summaries](summary.csv) · [Per-request timings](timings.csv) · [Paired results](comparisons.csv) · [GPU and host load](load.csv) · [Prefill by prompt length](PREFILL.md)

All three headline speeds are medians of per-reply decode rates. Requests ran one at a time. Across the full 24 requests, the tuned model returned 4,855 output tokens in 35.00 seconds, or **139 output tokens/s** including the initial waits. A separate instrumented replay measured a median **27.1 ms** for prefill on the same short prompts.

## How long each reply took

These are group medians for the tuned server at temperature 0.7. Each group has six prompts. The two time columns measure the first visible text and the complete reply from the same starting point. Word counts are approximate. Each column is summarised separately.

| Request type | Words | First text | Full reply | Decode tokens/s |
|---|---:|---:|---:|---:|
| Text to a friend or group | 27 | 48 ms | 0.26 s | 161 |
| Email or work update | 95 | 51 ms | 0.79 s | 171 |
| Ordinary chat question | 353 | 49 ms | 3.32 s | 139 |
| Longer writing request | 135 | 51 ms | 1.33 s | 135 |

The everyday chat questions were open-ended. The model often gave lengthy answers. The longer writing requests included word-count or paragraph guidance. All 24 replies finished naturally with the 1,536-token ceiling. The [saved stream records](results/tuned7.jsonl) include the prompt, generated text, token counts, timestamps and finish reason for each request.

## How much the draft helped

| Sampling | Configuration | Decode tokens/s | Output tokens | Time for 24 requests |
|---|---|---:|---:|---:|
| Temperature 0.7 | Plain 4B | 103 | 5,137 | 51.35 s |
| Temperature 0.7 | Compressed draft | 146 | 4,855 | 35.00 s |
| Greedy | Plain 4B, repeat | 103 | 4,958 | 49.34 s |
| Greedy | Compressed draft | 150 | 4,911 | 34.13 s |

At temperature 0.7 the tuned server finished 23 of 24 requests sooner. The summed time fell by **31.8%**, with 5.5% fewer output tokens. Only one reply was identical across the sampled configurations. In this run the plain server actually started a little sooner, at a median of 43 ms. The advantage came during generation.

With greedy sampling, nine replies matched byte for byte across configurations. These 577 tokens took 5.87 seconds on the repeated plain run and 3.85 seconds with the compressed draft, a **34% reduction**. Eight of nine finished sooner. This subset includes five short texts and uses the same prompts as the other comparisons.

The first greedy plain run took 67.60 seconds during substantial host contention. A single email waited 8.06 seconds for its first token. The repeat produced exactly the same text for every prompt in a different request order. Both plain runs had a median decode rate near 103 tokens/s. Both are included in the data as [the initial run](results/plain0.jsonl) and [the repeat](results/plain0b.jsonl). The table uses the faster baseline to avoid crediting the draft with the stall.

## Optional 8-bit output layer

The experimental `head8` profile changes the main model’s final projection. It kept the same compressed draft and reached **161 tokens/s** at temperature 0.7. The [24 sampled replies](results/head7.jsonl) took 32.08 seconds for 4,890 tokens, about 113 words per second including the initial waits. First visible text arrived after a median of 51 ms.

Compared with the standard tuned profile, 22 of 24 requests finished sooner and the total time fell by 8.35%. Seven replies matched exactly. With greedy decoding, [the same profile](results/head0.jsonl) reached **171 tokens/s** and finished the set in 30.63 seconds. Writing quality was not scored, so the original output layer remains the default.

## Scope

These are warm single-user English message timings for a particular GPU, model and set of short prompts. CPU builds and disk activity varied. No answer-quality score is implied. Speculative verification can change greedy output through numerical differences, and sampling produces further variation. The benchmark excludes startup, network transit from the laptop and rendering in a chat UI. Reading a long conversation can increase the wait for the first word.
