# How long Rake spends reading the prompt

On the RTX 3060, the tuned Qwen3-4B model took a median **27.1 ms** to prefill a short message. The 24 prompts contained 19 to 63 tokens after chat formatting, with a median of 42.5. The [instrumented replay](prefill/tuned-chat.jsonl) measured 0.05 ms median queuing and 31.7 ms median time to the first visible text. Each median is calculated independently.

The [original run](results/tuned7.jsonl) measured a 49.8 ms median wait for first text at the client. It did not record the internal prefill metric. The two runs used the same prompts and generation settings. Treat 27.1 ms as a new measurement. Subtracting it from the earlier 49.8 ms would mix two different runs.

## One active request

The server could schedule up to four sequences. A single client waited for the end of every stream before submitting the next request. The 146 output tokens/s in the [message benchmark](README.md) is the median of the 24 individual decode rates, excluding the first token-bearing event. Dividing the total output count by summed request time gives 139 output tokens/s including prefill and other waits. Both describe a single stream.

In the tuned replay, the engine spent a combined 689 ms prefilling 1,018 input tokens across 24 sequential requests. That worked out to 1,477 input tokens/s and **2.0% of the 34.36 seconds** spent on those requests. This percentage depends on the mix of prompt and reply lengths.

## Prefill across profiles

Each row shows medians from a separate replay of the same 24 short messages with the server already warm. The three profiles ran at different times while other work was running on Rake. Differences of a few milliseconds can reflect host load.

| Profile | Engine prefill | Queue | First visible text |
|---|---:|---:|---:|
| [Plain vLLM](prefill/plain-chat.jsonl) | 22.7 ms | 0.022 ms | 27.4 ms |
| [Compressed draft](prefill/tuned-chat.jsonl) | 27.1 ms | 0.050 ms | 31.7 ms |
| [Experimental 8-bit output layer](prefill/head-chat.jsonl) | 31.4 ms | 0.062 ms | 36.5 ms |

The 8-bit replay encountered several stalls. In the largest first-text delay, `long-6` took 1.21 seconds to show text despite 40.4 ms of prefill and 0.06 ms in the queue. The remaining delay is outside those two intervals. The counters cannot establish its cause. The maximum first-text delays for the plain and tuned replays were 46.1 and 49.0 ms respectively.

## Effect of prompt length

The following are medians of eight requests per length on the tuned profile. I used synthetic English text to control the token count. The server recomputed the full prompt on each request, with prefix caching disabled. The input rate divides total prompt tokens at each length by the corresponding total engine prefill time.

| Input tokens | Prefill | First visible text | Input tokens/s |
|---:|---:|---:|---:|
| 64 | 27.7 ms | 32.7 ms | 2,309 |
| 128 | 47.0 ms | 51.7 ms | 2,722 |
| 256 | 86.6 ms | 91.3 ms | 2,956 |
| 512 | 166.8 ms | 172.1 ms | 3,070 |
| 1,024 | 332.5 ms | 339.0 ms | 3,081 |
| 2,048 | 686.7 ms | 696.5 ms | 2,986 |
| 3,072 | 1,067.5 ms | 1,079.0 ms | 2,876 |
| 4,000 | 1,442.7 ms | 1,458.5 ms | 2,771 |

The length test allowed only eight output tokens to isolate the initial wait. It gives no estimate of sustained decode speed at long contexts. The server context limit was 4,096 tokens, including output. The GPU reached its 83 °C target during this sweep and reported software thermal slowdown at one spot check. At 4,000 tokens the eight observations ranged from 1.431 to 1.455 seconds for prefill.

## How to check the numbers

[vLLM’s engine events](https://docs.vllm.ai/en/latest/design/metrics/#engine-core-events) measure prefill from scheduling to the first generated token. This includes work inside the engine. Queueing is counted separately. Time to first visible text is measured from sending the request over an established loopback connection through receipt of the first non-whitespace text.

The [client](prefill.py) reads the vLLM metrics endpoint immediately before and after each streamed request. The difference in `vllm:request_prefill_time_seconds_sum` is attributed to the request only if the corresponding count increases by one. The saved counters also verify that computed KV tokens equal the full input length. Each run has two warm-up messages. The [length test](prefill/tuned-lengths.jsonl) also warms each length once, then rotates the order across eight rounds.

Run `python3 -SB check_prefill.py` in the extracted benchmark directory to verify the counter differences, prompt token counts and absence of overlapping requests, and regenerate [the summary](prefill/summary.csv). To repeat the measurements, follow the [server setup](REPLAY.md) and run these commands from the extracted directory with the tuned server named `demo` active.

```bash
python3 -SB prefill.py demo example-chat.jsonl --mode chat
python3 -SB prefill.py demo example-lengths.jsonl --mode lengths
```

For the two other profiles, stop the server, start `bash quick.sh control demo` or `bash quick.sh head8 demo` as appropriate, and repeat only the chat command with a fresh filename. Use a dedicated server and one client. Metrics collection takes place outside the timed requests. Host load, GPU clocks and sampling can vary between runs.
