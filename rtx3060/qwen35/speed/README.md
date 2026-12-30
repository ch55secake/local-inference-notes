# A faster Qwen3.5-9B on Rake

For the current [Qwen3.5 chat profiles](../boost/README.md), log in to Rake and run `bash chat9.sh demo swift` for 9B or `bash chat9.sh demo swift4` for 4B from `~/qwen35`. The [Steady measurements](../latency/README.md) cover the earlier fix for streaming pauses. The results below describe the previous setup.

On the 12 GiB RTX 3060, the **8-bit output layer** is my pick for everyday English messages. It streamed at a median **116.1 tokens/s** across 24 prompts and **114.2 tokens/s** across 12 fresh ones. Peak device use was **8.44 GiB during chat** and **9.32 GiB including startup and long prompts**. Use the default fast profile if you want to keep the main model at the checkpoint's original precision.

[Compare the actual streams and replies](compare.html) · [All measurements](summary.csv) · [New messages](holdout.csv) · [Exact replies](validation.csv) · [Prefill](lengths.csv) · [Run the experiments](REPLAY.md)

## Use it on Rake

Log in and use the installation in your home directory. This account has its own launcher, virtual environment, cache and session files. The large model and library files share disk storage with the benchmark installation. Check for a running server first.

```bash
cd ~/qwen35
python3 -SB status9.py demo
```

If `demo` is stopped, run `bash chat9.sh demo head8` in the foreground. Wait for it to be ready. Use a second shell on Rake to send a message. If the server is already running, use it directly.

```bash
cd ~/qwen35
printf '%s\n' 'Write a quick thank-you to a friend who helped me move.' | python3 -SB ask9.py demo
```

To release the GPU, run `bash stop.sh demo` from `~/qwen35`. The OpenAI-compatible endpoint uses a random loopback port and a private key. The model name is `bench`. The client reports initial delay, streaming speed and elapsed time separately. Pass `--temperature 0` to the client for greedy generation. No service starts automatically.

## One active chat

These are warm medians on the same 24 English prompts. Pooled speed divides the total streamed tokens after each first event by the total time streaming them. It gives long replies more weight. Model, chat and peak memory are in GiB. Model is the engine's reported allocation. Chat is total device use during the message test. Peak includes startup and input lengths through 4,000 tokens, taking the maximum over repeats.

| Profile | Median tokens/s | Pooled tokens/s | First text | Model | Chat | Peak | Six greedy matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous tuning, one draft | 63.3 | 62.6 | 55 ms | 7.66 | 8.90 | 9.75 | Reference |
| `lean` | 92.7 | 90.2 | 55 ms | 7.67 | 8.91 | 9.77 | 6 |
| `fast` (default) | 101.1 | 95.4 | 55 ms | 7.88 | 9.22 | 10.08 | 6 |
| `head8` | 116.1 | 107.5 | 50 ms | 7.00 | 8.44 | 9.32 | 6 |
| `head4` | 123.4 | 115.0 | 65 ms | 6.53 | 7.96 | 8.84 | 4 |

All profiles use the same 4-bit AWQ checkpoint. Its original output layer has 248,320 rows stored at 16 bits per element. The fast profile uses a compressed copy of 98,304 common rows for the predictor plus 288 rows from the end of the vocabulary. The main model still scores every token at the checkpoint's precision. The two experimental output modes also compress that final layer for the main model in GPU memory. They can change its predictions. The files on disk stay unchanged.

**For identical output**, the previous tuning took 3.233 s to produce 192 tokens over six greedy messages. The fast profile took 2.095 s and the 8-bit output layer took 1.882 s, a 42% reduction in elapsed time for the latter. With the 4-bit output layer two replies changed. One opened with “Hi team” instead of “Hey team”, and another reworded an invitation for coffee. All four profiles passed eight copy checks with multilingual text, punctuation and code. This small check cannot establish general quality or equivalence.

**For sampled messages**, the previous tuning took 90.51 s to return 5,601 tokens. The 8-bit run took 49.96 s for 5,265 tokens. The 4-bit run took 50.58 s for 5,559 tokens. Both streamed faster and finished sooner than the previous tuning on every prompt. Equal seeds can yield different answers, so these totals reflect both speed and verbosity. The [category breakdown](categories.csv) separates short texts, work emails, conversations and longer writing.

## What helped

Doubling the number of greedy proposals with the whole vocabulary moved the median from 63.3 to 63.8 tokens/s. Three probabilistic proposals using the whole vocabulary reached 62.4. Keeping those three proposals and scoring a smaller set of candidate rows brought the median to 92.7 at the same device memory reading. The predictor can get more guesses wrong and still save time when its reads are much cheaper.

The 8-bit output layer mainly speeds up generation. Processing 4,000 input tokens took 2.45 s compared with 2.38 s for the previous tuning. The best settings for a long input with a very short answer may differ from these results.

## Limits of the comparison

The original one-draft reference (`qzref`) ran at 63.3 tokens/s. A repeat (`qzret`) produced all 24 replies byte for byte at 63.6 tokens/s. Its median first visible text rose from 55 to 121 ms and two large stalls added about 15 s. On the 12 fresh prompts the repeat overlapped heavy host memory and storage pressure. One reply fell to 4.6 tokens/s. The fresh results give separate operating measurements. All headline speed gains use the first 24-message reference.

The fast profile returned 5,228 tokens in 55.85 s on its first run. Under high host load, the repeat (`qzbest`) needed 150.63 s for the same 24 replies byte for byte, even though its median streaming rate was 95.8 tokens/s. Its pooled rate fell to 51.1 tokens/s. A median can hide long pauses in a handful of requests. In the viewer, compare the fast runs on `long-6` to see a delay of over 20 seconds before the first text.

The GPU reached 85.5 °C in a length sweep. Thermal limiting, CPU load and concurrent Rust builds varied across runs. One 4-bit greedy request took 1.17 s during heavy storage activity. The repeat reference took about 402 s from launch to the chat sampler. Startup is excluded from response timings. The experiments use a 4,096-token context, one active streaming client, no prefix caching and thinking off. The predictor's shortlist favours English. Other languages and concurrent workloads may perform differently.
