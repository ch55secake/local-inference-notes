# Faster Qwen3.5 chat and a predictable first message

On Rake’s 12 GiB RTX 3060, **Sprint 4B** showed the first text of the short cheese essay in **39 ms** on the first installation test and **48 ms** on a fresh launch under heavy load. Both replies contained 474 tokens and finished in about **2.2 seconds**. The earlier terminal run waited **33.11 seconds** before showing text. These timings start with a running server. Starting vLLM took **102.55 and 442.86 seconds** across the two Sprint launches, including the new warmup.

[Read the replies side by side](compare.html) · [Client guide](install/README.txt) · [Replay the measurements](REPLAY.md)

## Try it

Start the server in one terminal on Rake and leave it open.

```bash
cd ~/qwen35
bash chat9.sh demo sprint4
```

In a second terminal, wait until chat is ready and send a message.

```bash
cd ~/qwen35
python3 -SB status9.py demo --wait --memory
echo 'Write me a short essay about cheese' | python3 -SB ask9.py demo --quick --gaps
echo 'Write me a long essay about cheese' | python3 -SB ask9.py demo --write --long --gaps
bash stop.sh demo
```

To send several independent prompts without paying Python startup time for each one, run `python3 -SB ask9.py demo --interactive --quick --gaps` while the server is running. Each line is a new request. Ctrl-D exits the client.

In [local command timings](commands.csv), the first visible byte arrived a median **76.4 ms** after starting a fresh Python command (five trials) and **42.6 ms** after submitting a line to the open client (nine trials). With just `--quick`, the medians were **76.8 and 35.8 ms**. Opening the client itself took 41–45 ms once. All nine interactive replies matched the corresponding one-shot text exactly. The same short prompt was used each time. The trials were sequential and the server was busy enough that one raw interactive request took 121 ms. These timings exclude SSH and local terminal rendering.

I would use **normal verification** for most work. Omit `--quick` to use it. For a disposable draft use `--quick`. For a speed test using the original unrestricted sampler add `--raw` to `--quick`. Choose `swift4` to use the earlier 4B scoring or `swift` for 9B. The default launcher choice remains `fast`. Only one server should use the card at a time.

## The same five cheese prompts

Each row pools five sequential responses after warmup. The elapsed time includes the request and all streaming. The first column of rates includes the initial wait. The second starts at the first reported token. Each run used temperature 0.7 and seed 359, with no prefix caching. Replies can differ in length and content.

| 4B setting | Tokens/s overall | Tokens/s streaming | Total | Median first text | Most repetition in one reply |
|---|---:|---:|---:|---:|---:|
| Original Swift quick | 259.3 | 260.9 | 25.18 s | 32 ms | 76.4% |
| Sprint `--quick --raw` | 278.9 | 280.8 | 24.05 s | 35 ms | 57.8% |
| Sprint `--quick` | 208.7 | 209.8 | 31.71 s | 37 ms | 0% |
| Swift with the new `--quick` | 189.0 | 189.8 | 35.09 s | 34 ms | 0% |
| Sprint normal | 181.0 | 181.7 | 36.68 s | 35 ms | 0% |
| Sprint `--write` | 169.5 | 170.1 | 38.98 s | 34 ms | 0% |
| Original Swift normal | 171.2 | 171.8 | 38.28 s | 32 ms | 0% |

Raw speed increased by **7.6%** over the earlier unrestricted quick sampler. Two raw replies exceeded 300 tokens/s overall. In those replies **43% and 58%** of overlapping 12-word sequences had already appeared. A six-proposal pilot managed **396 tokens/s** on the two longest prompts, with repetition as high as **93%**.

The updated `--quick` restricts the sampler to the 20 leading tokens and adds a 1.08 repetition penalty. It cost 7.65 seconds across the five prompts compared with Sprint raw. Under these same settings Sprint finished **all five** prompts sooner than Swift, saving 3.38 seconds across them. The longest gap between pieces of text on Sprint quick was 16.9 ms.

I repeated both quick settings on the final installation after restarting the server. The [ten replies](data/wzfive.jsonl) all matched the first run byte for byte. Unrestricted quick delivered **280.1 tokens/s** and the updated quick setting delivered **209.4 tokens/s**. Compared with the original unrestricted sampler, Sprint raw finished just two of the five essays sooner. Its worst repetition occurred on different prompts. Compared with Swift using the new controls, Sprint quick once again finished all five sooner. During this restart one quick response paused for 132 ms. The pressure counters recorded just 11.5 ms of I/O stalls during that response, so its full delay is unexplained.

In every row, only the short essay ended naturally. The other four hit the 1,536-token cap. `--long` allows up to 3,584 generated tokens for short inputs. In the installed client run, `--write --long` on the long cheese prompt finished naturally after **1,984 tokens in 11.95 seconds**. Two of four earlier normal responses using the higher cap still ran out of space. The server allows 4,096 tokens including the prompt.

## How much of the speed is useful?

Across [30 paired prompts](combined.csv), normal Sprint reduced total time by **9.1%**, from **69.89 to 63.51 seconds**. Output fell from 12,157 to 12,122 tokens, a change of just 0.3%. The new profile finished 24 of 30 prompts sooner. Only three normal replies matched byte for byte across the two profiles. Median first text rose from 33 to 37 ms. Both servers were already warm.

| Same sampler on each server | Swift, tokens/s | Sprint, tokens/s | Change | Sprint finished sooner |
|---|---:|---:|---:|---:|
| Normal | 173.9 | 190.9 | +9.7% | 24/30 |
| Quick with repetition penalty | 193.6 | 213.9 | +10.5% | 19/30 |
| Original unrestricted quick | 233.0 | 250.4 | +7.5% | 20/30 |

The 30 cases consist of 18 earlier everyday prompts and 12 new writing prompts held out before comparing the installed profiles. Each pair below uses the same settings, prompts and seeds. A speed gain measures the relative change in pooled throughput.

| Sampler | Swift 4B | Sprint 4B | Speed gain | Total time, Swift → Sprint | Sprint finished sooner |
|---|---:|---:|---:|---:|---:|
| Normal | 167.9 tokens/s | 186.2 tokens/s | 10.9% | 43.97 → 40.71 s | 9/12 |
| Quick | 188.6 tokens/s | 212.4 tokens/s | 12.6% | 37.88 → 34.88 s | 6/12 |
| Raw | 232.5 tokens/s | 252.1 tokens/s | 8.4% | 30.98 → 28.50 s | 8/12 |

The three long essay requests hit the cap on both profiles. On the Sprint essay about textiles, repeated 12-word sequences accounted for 0%, 8.3% and 29.8% respectively. Swift quick had no such repeats on the new prompts. There is a small latency trade-off too. The median time to first text on these prompts rose from 32–34 ms on Swift to 37–39 ms on Sprint. The launches ran at different times, under changing disk activity and thermal load.

Across the 18 earlier everyday prompts, ordinary Sprint generated 4,539 tokens in **22.80 seconds**. With quick enabled it generated 4,864 tokens in **22.48 seconds**. Generating more tokens per second saved just **0.32 seconds** here because quick wrote longer replies. All 54 Sprint responses in this set ended naturally. Under quick sampling the older Swift profile finished the 18 prompts in 21.71 seconds. Sprint quick finished more individual prompts sooner, but spent 0.77 seconds longer across the set. The [paired table](paired.csv) separates comparisons where the text matched.

Repetition is easy to count. Truth is harder to check. The first Sprint quick reply incorrectly presented cheese as central to a traditional Passover Seder plate. Compare [the actual reply](data/wsstart.cli) with [Chabad’s description of the plate](https://www.chabad.org/holidays/passover/pesach_cdo/aid/664487/jewish/The-Seder-Plate.htm). On [30 exact-answer checks](checks.csv) at 0.7, Sprint normal, quick and raw each scored 18/30. This small check focuses on copying and transformation tasks. It cannot establish that the three modes are equally accurate. Use care with names, numbers, history and code.

## Where the 33 seconds went

Before running any new requests, I read [the server counters](data/initial.txt). They show the same 6,530 output tokens and five completions as [the terminal capture](data/observed.json). Across those calls vLLM reported **33.219 s** to the first token, **33.146 s** of prefill and **0.405 ms** in the queue. Four requests showed text within 45 ms. The expensive first use occurred inside the engine’s prefill interval. That timer includes more than prompt arithmetic.

On the same server the first test of normal verification waited 14.28 seconds, with 10.83 seconds of I/O pressure during the request. Repeating it took 34 ms to first text. Other unprepared paths cost 7–16 seconds. Some compiler cache indexes from my earlier experiments still referred to a removed directory. I corrected [11 verified indexes](data/cache-report.json) after backing them up and changed the launcher to use the canonical cache directory. The aggregate counters cannot assign the full original delay to one cause.

The launcher now runs eight short probes after HTTP health. After a 121-second idle interval, a new quick request showed text in 46 ms and an immediate repeat took 35 ms. The client waits for the matching server’s readiness marker and includes an early caller’s wait in a separate timing line. The probes finish once per launch. No requests run in the background after readiness. In a separate trial with [18 sampler cache entries withheld](compile.csv), startup took 165.57 seconds and the probes took another 6.11 seconds. Fourteen entries were rebuilt by readiness. The following eight client calls showed text in 50–54 ms with no further cache changes.

A deliberately early client on Swift 4B waited 181.62 seconds for readiness, then reported 41 ms to first text. The client prints both numbers, so a cold server cannot silently appear to have served a request in 41 ms.

## Starting vLLM on a busy SSD

While the server is loading, run `python3 -SB status9.py demo --memory` in a second shell. It reports the server’s host memory, swap and I/O stalls. The stall total includes startup and all calls so far. The 10-second average helps distinguish recent stalls from earlier ones. Add `--wait` to get the totals when the server is ready.

The first Sprint launch needed 101.50 seconds to reach HTTP health and another 1.05 seconds to warm the eight paths. On the next launch, under heavy concurrent disk activity, those times were 441.67 and 1.19 seconds. The second run included 340.39 seconds with at least one server task stalled on I/O. The [stage timings](phases.csv) show that 343.57 seconds elapsed before the model-loading message appeared. Most of the delay came before loading weights. The [whole-drive measurements](disk.csv) show 84.6% busy time over 255 seconds near the end of that launch, including disk activity by other processes. They cannot attribute an individual read to vLLM.

Peak whole-device usage was **6.3 GiB of VRAM** on both Sprint launches. On the longer generation runs the GPU reported thermal slowdown, peaking at 85.1 °C. The hardware settings were unchanged. The first launch let Linux retain clean checkpoint pages. Other jobs reclaimed much of that cache. The final launcher releases those pages after loading as before. The two launches differ in workload as well as memory settings.

Under extreme disk pressure shutdown can also stall. The original server and the second Sprint run needed a forced exit of the remaining API process after model and HTTP shutdown. `bash stop.sh demo` waits 60 seconds, then leaves the private endpoint files in place if the process is still alive. Run it again after the server exits to clean those files.

There can still be pauses after the first word. One installed normal essay had a 1.34-second gap during heavy host pressure. The request recorded 5.47 seconds of overlapping memory and I/O stalls in the vLLM scope. The server used no swap. The longest pauses on the 12 new writing prompts were under 24 ms for all three Sprint modes. These are single-machine observations under varying CPU, disk and thermal load.

## Does the same warmup work on 9B?

The installed `swift` profile needed **790.25 seconds** to start on a heavily loaded SSD. Its [eight warmup probes](data/wy.warm) took 7.77 seconds. On the first normal probe the server waited 4.45 seconds before producing text. The first actual `--quick` command showed text after **37 ms** and finished 510 tokens in **4.13 seconds**. The same prompt with normal verification showed text after 35 ms and finished 667 tokens in 6.40 seconds. The [status readout](data/wyready.txt) recorded 649 seconds of I/O stalls by readiness. This was one launch under different conditions from the 4B runs. It cannot isolate a model-size effect on startup.

Both models hit the same limit on the last two cheese essays with the new `--quick`. The 4B rerun generated 3,072 tokens in **14.38 seconds**. The 9B run generated 3,072 in **26.06 seconds**. Neither run repeated a 12-word sequence in these replies. The texts differ. Read them in the “When speed misleads” tab of the [comparison](compare.html).

Across four shorter essays about cheese, chocolate, spices and maps, 9B averaged **106 tokens/s** with normal verification, **122** with quick, and **132** with raw. These rates include the initial request time. One raw answer had a 746 ms gap. The whole card peaked at 9,627 MiB during startup and showed about 8,831 MiB during the essays.

On the 30 exact-answer checks, 9B scored **20/30** with normal and quick, **19/30** with raw and **21/30** with greedy decoding. All modes passed the eight copy tasks and four JSON tasks. Even the best 9B run missed three of the six arithmetic checks. [Results by task](checks.csv) include the 4B controls.

## Why Sprint can run faster

The 4B checkpoint ties the input embeddings and output weights. Sprint retains those original weights, scores every token with a 4-bit projection, then recomputes the leading 64 scores with the original weights. It proposes four tokens per step from 40,960 English-ranked ordinary tokens plus 288 special entries. The main model evaluates all 248,320 token IDs. Normal requests use block verification. Quick requests can use lossy FLy verification. See [the source notes](SOURCES.md) for the model, draft index, verifier and writing sampler.

Across **3,816 shared scoring positions**, a plain 4-bit projection differed from the original top choice 194 times. The previous 8-bit layer differed 22 times. The 64-candidate update differed once. The positions include speculative branches and are correlated. This measures agreement with Qwen’s output layer, independent of correctness.

Holding the draft settings fixed, 17 of 18 everyday responses matched the unmodified output layer byte for byte. The matching responses took 19.30 seconds with the 64-candidate update and 23.25 seconds with the original output weights, a 17.0% reduction. All six 256-token greedy responses also matched and took 7.82 versus 9.45 seconds. All four short essays matched in both modes. Normal time fell from 13.15 to 10.89 seconds and unrestricted quick time from 10.44 to 8.68 seconds. The new scoring remains approximate and is available only through the optional profile.

[Request timings](requests.csv) · [Aggregate rates](summary.csv) · [Command-line runs](client.csv) · [Startup and GPU use](startup.csv) · [Projection errors](scores.csv) · [Experimental runs](REPLAY.md)
