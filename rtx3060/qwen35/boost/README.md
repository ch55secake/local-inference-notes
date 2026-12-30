# Swift chat on Rake before the Sprint update

For the [current chat profiles and first-message measurements](../warm/README.md), start `bash chat9.sh demo sprint4` from `~/qwen35` on Rake. The [reply viewer](../warm/compare.html) compares speed and repetition. The [client guide](../warm/install/README.txt) covers the updated `--quick` flag and `--long`. The results below describe the earlier Swift release and its original unrestricted quick sampler.

For everyday writing, try **`swift4`**. It ran the 18 new prompts in **25.84 seconds** on the 12 GiB RTX 3060. The same test took 44.92 seconds on the previous 9B `steady` profile. To keep the 9B model, choose **`swift`**. With identical text on six fixed-length prompts it cut elapsed time by **6.7%**.

[Read the replies side by side](compare.html) · [Client guide](installed/README.txt) · [Reproduce the tests](REPLAY.md)

## Use it

Start one server in a terminal on Rake. Change `swift4` to `swift` to use 9B.

```bash
cd ~/qwen35
bash chat9.sh demo swift4
```

In another terminal, run the status command. Once it says ready, send a prompt.

```bash
cd ~/qwen35
python3 -SB status9.py demo --memory
echo 'Write me a short essay about cheese' | python3 -SB ask9.py demo --gaps
```

Add `--quick` for an optional rough draft. You can change it for each request on either Swift server. It relaxes verification and can reduce accuracy. Leave it off for code or answers you need to rely on. `--gaps` reports pauses between pieces of text.

```bash
echo 'Write me a short essay about chocolate' | python3 -SB ask9.py demo --quick --gaps
bash stop.sh demo
```

Stop the current server before switching models. The existing `steady`, `fast`, `head8`, `head4` and `lean` choices remain available. Omitting the profile still selects `fast`.

## How much time did it save?

One local vLLM request at a time, measured from sending the request through the final stream marker. The [18 new prompts](heldout.json) include three each for essays, messages, email, explanations, coding and fiction. All 90 replies finished naturally. These are pooled rates for sequential requests. Server startup is separate.

| Profile | Output tokens | Tokens/s including initial wait | Total time | Median first text | Longest text gap | Finished sooner than Steady |
|---|---:|---:|---:|---:|---:|---:|
| 9B Steady | 4,955 | 110.3 | 44.92 s | 44 ms | 29.4 ms | — |
| 9B Swift | 4,937 | 116.6 | 42.34 s | 45 ms | 27.8 ms | 12/18 |
| 9B Swift with `--quick` | 4,530 | 137.0 | 33.08 s | 45 ms | 28.3 ms | 18/18 |
| 4B Swift | 4,773 | 184.7 | 25.84 s | 33 ms | 18.9 ms | 18/18 |
| 4B Swift with `--quick` | 4,567 | 235.4 | 19.40 s | 32 ms | 17.0 ms | 18/18 |

The [direct command-line runs](client.csv) below used the two original essay prompts. The client defaulted to seed 359 and temperature 0.7. The first cheese request on each server included the initial request warmup.

| Profile | Cheese | Chocolate | Normal essay VRAM |
|---|---:|---:|---:|
| 9B Swift | 6.465 s for 667 tokens | 5.157 s for 547 tokens | 8.62 GiB |
| 9B Swift with `--quick` | 4.901 s for 645 tokens | 4.086 s for 555 tokens | Same server |
| 4B Swift | 2.468 s for 410 tokens | 2.805 s for 470 tokens | 6.31 GiB |
| 4B Swift with `--quick` | 1.682 s for 386 tokens | 1.788 s for 399 tokens | Same server |

**Answer length matters.** On the 18 new prompts, 9B quick finished 26.4% sooner than Steady and wrote 8.6% fewer tokens. On the separate set of 12 mixed prompts, normal 9B Swift streamed faster on 11, yet took 49.63 seconds overall against 47.92 seconds for Steady. One Python bar-chart answer grew from 258 to 1,403 tokens. The [viewer](compare.html) lets you inspect both versions.

For short writing, the median of the three new texts was 111 ms on normal 4B and 147 ms on normal 9B. For the three emails, the medians were 433 ms and 663 ms respectively. For a large input, [prefill](prefill.csv) dominated the wait. On 1,024 input tokens the model spent about 345 ms on 4B and 630 ms on 9B. At 4,000 input tokens those times reached 1.38 s and 2.49 s.

## What changed?

The 9B model keeps Steady's 8-bit output projection. Swift halves the draft's ordinary vocabulary to 49,152 rows plus 288 special rows, uses a 4-bit draft output and an 8-bit predictor projection, and scales the draft temperature by 0.8. The target still scores all 248,320 tokens. The 4B model shares its input and output weights, so the plugin keeps the original embedding lookup and applies the 8-bit projection only to output scores.

Both Swift profiles propose four tokens per step and use [block verification](https://arxiv.org/abs/2403.10444) by default. Each of the six 256-token greedy prefixes matched exactly between Steady and regular 9B Swift. These took 13.35 s and 12.45 s respectively. The average measured time per drafting step fell from 23.76 to 21.92 ms. The six short greedy messages also matched. Sampled replies can still differ for the same seed.

On an eligible single sampled request, `--quick` uses [FLy](https://arxiv.org/abs/2511.22972) with a one-token window. It accepts some drafts that normal verification rejects. On the new prompts 9B delivered about 3.12 tokens per step with quick, up from 2.63 in normal mode. The command-line client rejects quick with greedy settings. The underlying plugin uses regular verification for greedy, unmarked and mixed requests. Both Swift profiles passed repeated normal–quick–normal switching tests.

**Accuracy needs separate checks.** At temperature 0.7, Steady scored 21/30, normal 9B Swift 20/30, 9B quick 19/30 and both 4B modes 18/30 on [short exact-answer checks](checks.csv). This small sample cannot establish a model ranking. In new prompt 14, the 4B quick TypeScript function declared a string return type but returned an object, and its example lost one event. Code correctness and open-ended writing quality were not systematically graded. These timings measure how fast replies arrive.

## System costs

The last two installed launches took about 95 s for 9B and 39 s for 4B. Loading time varied with disk activity and compilation. Peak sampled VRAM across each run was 9.48 GiB and 7.02 GiB respectively. During all six normal essays, peak sampled usage was 8.62 GiB and 6.31 GiB. The GPU reported thermal slowdown under sustained load, with peak readings around 85–86 °C. The tests used the existing clock, power and fan settings.

The server runs in a temporary systemd user scope with swap disabled. It selects an 8 GiB soft host RAM limit and bounded checkpoint read-ahead if at least 10 GiB is available, otherwise a 6 GiB soft limit. Neither installed test server used swap. A first launch can still take minutes. Rake already had the checkpoints. The chat installation shares the 4B weight file read-only through a hard link, avoiding a second 3.76 GiB copy.

[Summary and draft counts](summary.csv) · [Per-request timings](timings.csv) · [Client output](client.csv) · [Startup and memory](startup.csv) · [Prefill](prefill.csv) · [Checks](checks.csv) · [Replay notes](REPLAY.md)
