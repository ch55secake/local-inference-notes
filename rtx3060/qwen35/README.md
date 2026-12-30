# Qwen3.5 on Rake’s RTX 3060

The [draft length study](stride/README.md) compares normal verification on the 4B profile. Four drafts worked well for chat. Six helped when returning an edited Python function. Try the [optional client](stride/CHAT.md) at `~/qwen35/stride`, [inspect the exact edits](stride/compare.html#order-fresh-6) or [replay the measurements](stride/REPLAY.md).

For the [current chat profiles and first-message measurements](warm/README.md), start `bash chat9.sh demo sprint4` from `~/qwen35` on Rake. The [reply viewer](warm/compare.html) compares speed and repetition. The [client guide](warm/install/README.txt) covers the updated `--quick` flag and `--long`. The [Steady measurements](latency/README.md) cover the earlier fix for streaming pauses. The results below describe the previous setup.

For ordinary English messages I would start with **Qwen3.5-4B**. It is a newer generation than Qwen3-4B-Instruct-2507 and took about 0.37 seconds for a short text and 1.20 seconds for an email. The larger **Qwen3.5-9B** also runs on this card. The original tuned Qwen3 setup remains available for its faster streaming.

[Read the 24 replies side by side](compare.html) · [Timings](summary.csv) · [By request type](groups.csv) · [Input length](lengths.csv) · [Reproduce the runs](REPLAY.md)

## Original benchmark account

The commands below assume an isolated benchmark directory. For chat, follow the [current launcher instructions](warm/install/README.txt).

```bash
cd $HOME/qwen35
bash quick.sh 4b mtp1 demo
```

From a second shell on Rake, use the local client after the server starts.

```bash
cd $HOME/qwen35
printf '%s\n' 'Write a casual thank-you to my flatmate for saving me some cheesecake.' | python3 -SB ask.py demo
bash stop.sh demo
```

To try the larger model, stop the previous server and use `bash quick.sh 9b shared1 demo`. This command enables the experimental shared loader described below. For the stock vLLM path, use `bash quick.sh 9b plain demo`. Both launchers use a private localhost port and key. The OpenAI-compatible model name is `bench`. The client defaults to greedy generation. The benchmark below uses temperature 0.7. No service starts automatically.

## Warm single-user measurements

These are medians across the same 24 short prompts, with six prompts in each category. The last two columns are per-category medians of full reply times. Prefill is the vLLM engine interval from scheduling until the first token. The first visible text column also includes the client and server overhead. Only one generation request was active at once. Thinking was disabled for Qwen3.5.

| Model and profile | Decode tokens/s | Prefill | First visible text | Short text | Work email |
|---|---:|---:|---:|---:|---:|
| Qwen3 4B tuned, instrumented replay | 144.2 | 27 ms | 32 ms | 0.25 s | 0.76 s |
| Qwen3.5 4B with one draft token | 103.5 | 95 ms | 106 ms | 0.37 s | 1.20 s |
| Qwen3.5 9B plain | 50.3 | 81 ms | 89 ms | 0.84 s | 2.64 s |
| Qwen3.5 9B with one draft token, shared loader | 62.5 | 90 ms | 104 ms | 0.58 s | 2.58 s |

The earlier Qwen3 headline of 146 tokens/s came from a separate run without internal timing counters. The newer models use their own tokenizer and sometimes wrote much longer answers. Across the 24 requests, the Qwen3 tuned replay returned 3,558 words in 34.36 seconds. Qwen3.5-4B returned 4,206 words in 57.54 seconds. All replies finished before the output limit. There was no independent quality assessment. In the viewer, try text 3 and switch the 9B profile to plain to see an example where a reply introduces an unwanted deadline placeholder.

## Fitting the 9B predictor

The standard 9B multi-token prediction path ran out of memory during startup. The optional [shared loader](shared_mtp.py) skips two temporary matrices that vLLM replaces with the main model's layers. It checks that both layers actually point to the correct modules. This avoided 3.79 GiB of temporary allocations. The [implementation notes](REPLAY.md) describe the failure, the checks and the version constraints. The loader runs only in the server started with the shared profile. The installed vLLM package and model weights remain unchanged.

9B decode throughput increased by 24.3%. The 24 sampled replies took 119.98 seconds without prediction and 94.14 seconds with prediction, including initial waits. The shared version finished 23 replies sooner. It also wrote 5.7% fewer tokens and returned 4,200 words compared with 4,435. Only one sampled reply matched exactly. Disk activity varied markedly between runs.

I repeated the six short texts at temperature zero. All six replies matched byte for byte and finished sooner with prediction, reducing total time for the same 192 tokens from **4.116 s to 3.265 s**. This is a 20.7% reduction on a small set of prompts. These checks do not establish general output equivalence.

## Longer prompts

Median engine prefill times for synthetic prompts, with prefix caching off and the full prompt processed each time, are below. The new models had three trials per length and the Qwen3 reference had eight. Host load varied substantially. Treat these as operating measurements on this machine.

| Input tokens | Tuned Qwen3 4B | Qwen3.5 4B | Plain Qwen3.5 9B | Qwen3.5 9B with prediction |
|---:|---:|---:|---:|---:|
| 512 | 167 ms | 170 ms | 315 ms | 311 ms |
| 1,024 | 333 ms | 331 ms | 615 ms | 629 ms |
| 2,048 | 687 ms | 659 ms | 1,234 ms | 1,241 ms |
| 4,000 | 1,443 ms | 1,309 ms | 2,437 ms | 2,441 ms |

## Fit and start-up

Both checkpoints are 4-bit community conversions from [cyankiwi](https://huggingface.co/cyankiwi). The [4B](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit) and [9B](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit) files together occupy about 12.3 GiB on disk. vLLM reported 3.29 GiB for 4B with its predictor and 7.49 GiB for plain 9B. Actual device use includes the cache, activations and runtime allocations. During message generation, peak samples reached 6,045 MiB and 9,119 MiB respectively. The profiles use a 4,096-token context and text only.

The first 4B launch took over twelve minutes with cold caches, first-use kernel compilation and concurrent storage activity. That time is excluded from the reply timings. The 9B plain run took over four minutes just to load and prepare weights on the busy host. Loading is highly sensitive to host activity.

With the shared loader, the 9B model plus predictor used 7.66 GiB for model loading. The maximum sampled device use was 9,111 MiB during message generation and 9,987 MiB during the prompt-length sweep. These samples exclude startup. The GPU reached 85.5 °C in the plain 9B length sweep, so cooling and host activity may affect repeats.
