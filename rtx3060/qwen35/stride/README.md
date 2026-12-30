# Choosing the draft length for Qwen3.5 on a 12 GB RTX 3060

[Compare the replies and timings](compare.html) · [Client guide](CHAT.md) · [Replay the measurements](REPLAY.md) · [Protocol](PLAN.md)

**Keep four drafts for ordinary chat.** On 30 everyday requests the normal Sprint 4B verifier delivered **202.7 tokens/s** including the initial wait. Median first text took **33.8 ms** and the longest pause between visible chunks was **17.8 ms**. The server was warm and answered one user at a time.

This comparison uses Rake's 12 GB RTX 3060, Qwen3.5-4B AWQ and vLLM 0.36.0. The model proposes several tokens before checking them together. A shorter proposal saves work each step. A longer one can produce more text per step when the next words are predictable. Normal verification here means the same block verifier and approximate Sprint output scoring as in the [previous study](../warm/SOURCES.md). The main projection scores all token IDs at four bits and then recalculates the leading 64 with the original weights. No timed comparison uses relaxed verification or prefix caching.

**When returning a whole function with a small change**, six drafts were about **6% faster** than four with identical replies on 48 Python functions. Placing the instruction at the end improved accuracy. On 24 fresh functions it raised strict passes from **8 to 14**. In [command-line trials](edits-cli.csv) the combined changes took 23.47 seconds versus 23.70 for plain four-draft calls. Ten answers still failed. The [optional client](CHAT.md) in `~/qwen35/stride` exposes that combination as `--edit`. It prints suggestions and leaves the source file alone.

[Inspect the six fixes](compare.html#order-fresh-6) · [Check draft length with the same prompt](compare.html#order-fresh-first) · [Compare automatic length](compare.html#xfresh)

## Does the model finish the right edit?

The model missed requested changes in the first 24 functions. For the next experiment, each function was sent in four conditions. The instruction came before or after the source, and the server proposed four or six tokens. The two blocks were otherwise identical. Every pair had the same input token count, seed, output limit and temperature zero. The trial used a balanced rotation of the four conditions across prompts. The judge compared the complete output after trimming outer whitespace. Every failure counted towards total time.

| Set and position of instruction | Exact at either length | Seconds at 4 | Seconds at 6 | Correct per minute at 6 |
|---|---:|---:|---:|---:|
| Earlier 24, first | 17/24 | 21.31 | 19.99 | 51.0 |
| Earlier 24, last | 19/24 | 21.25 | 20.05 | 56.9 |
| Fresh 24, first | 8/24 | 22.33 | 21.05 | 22.8 |
| Fresh 24, last | 14/24 | 23.37 | 22.08 | 38.0 |

The [fresh functions](placement.json) came from two generations of the benchmark code. Many requests included two or more changes. Putting the instruction last recovered six edits and lost none (two-sided exact paired p = 0.031). In one function the model originally updated three token limits and forgot to delete a line. With the instruction last it made both changes. The earlier functions gained three and lost one because the model wrapped the right code in Markdown. Changing draft length gave the same answers. The two lengths therefore provide a single accuracy observation per prompt.

Across all 48, changing four drafts to six raised the rate from **262.6 to 279.3 tokens/s** with instructions first and **261.7 to 277.2** with instructions last. It finished sooner on 42/48 and 41/48 respectively. Those gains were 6.4% (paired interval 4.9–7.7%) and 5.9% (4.3–7.5%). All 96 matched comparisons had identical text, output token count and stop reason. The [order experiment](position.csv) tested a single model, one GPU and short, top-level Python functions. The results say little about repository-scale edits, programs in other languages or general coding accuracy.

In the CLI repeat on the fresh 24, each command started a new Python client. With the instruction first at four drafts, the client averaged **20.3 exact edits per minute**. With `--edit` at six drafts it averaged **35.8**. Putting the instruction last improved the score and lengthened the replies. Longer drafts recovered that time. All 48 responses matched their corresponding HTTP traces. This repeats the same prompts on the same checkpoint.

## Ordinary chat

These 30 prompts mix correspondence, explanations, stories and code. They include 18 earlier requests and 12 new ones. Every reply stopped naturally. All 18 earlier responses at four drafts matched the previous run, including the wording. Switching draft length often changes the answer with sampling enabled, even with the same seed.

| Drafts | Output tokens | Total seconds | Overall tokens/s | Streaming tokens/s | Median first text |
|---|---:|---:|---:|---:|---:|
| 4 | 7,909 | 39.01 | 202.7 | 207.5 | 33.8 ms |
| 3 | 8,305 | 41.20 | 201.6 | 206.1 | 32.9 ms |
| 2 | 7,432 | 38.28 | 194.2 | 198.8 | 33.5 ms |

The two-draft run finished 0.74 seconds earlier while generating 477 fewer tokens. Only one of its 30 replies was identical to the four-draft output. On the five original cheese prompts, the four-draft run generated 6,639 tokens at 188.3 tokens/s. Three drafts gained 0.48%. Only the first essay finished within 1,536 tokens in each setting. All five four-draft essays matched the earlier Sprint outputs. None of these timings measures factual accuracy.

## Writing and code

In the first [24 fresh prompts](contrast.json), each setting produced 256 tokens per request. With sampling at temperature 0.7, the fourth proposal survived verification in 29.1% of code steps and 8.4% of story steps. The four-draft runs spent about 12.25 ms per step in both groups. They earned about 3.02 tokens per code step and 2.26 per story step. Switching stories to three drafts and keeping code at four increased the pooled rate from 205.22 to 205.33 tokens/s. The estimated gain was 0.05% with a paired 95% interval from –1.46% to +1.57%. This did not meet the prespecified 3% criterion.

| Task | 4 drafts | 3 drafts | 2 drafts |
|---|---:|---:|---:|
| 12 sampled code prefixes | 237.8 | 233.8 | 216.4 |
| 12 sampled story prefixes | 180.5 | 180.7 | 177.3 |
| 12 greedy code prefixes | 240.8 | 237.5 | 217.1 |
| 12 greedy story prefixes | 172.0 | 179.0 | 179.7 |
| 12 complete new greedy stories | 166.9 | 173.5 | 175.9 |
| 12 small greedy code edits | 237.9 | 225.3 | 200.3 |
| 12 larger greedy Python edits | 263.3 | 244.9 | 210.6 |

Rates are pooled tokens/s including first text. All greedy replies in each row were identical across the three widths. Two drafts finished sooner than four on every story, and later on every code prompt. On the 12 new complete stories the improvement was 5.4% (paired interval 4.2–6.7%), saving 0.995 seconds across all twelve. Changing the draft length is a small benefit for this particular writing mode.

In the first experiment each width passed 9/12 small edits and 11/12 larger edits under greedy decoding. The larger tasks asked for specific changes to functions used by this experiment, preserving unchanged text. All three missed the same insertion of a minimum-temperature field. The judge compares text after trimming outside whitespace and never runs generated code. On 30 short exact-answer tasks with sampling every width passed 18. These tests are small and do not demonstrate general correctness.

The sampled small-edit run had a 322 ms delay on a four-draft Rust edit, with 245 ms of I/O stalls in the scope. Three drafts won the first pass by 3.2%. On repeating with the order reversed all 36 answers were identical to their first-pass counterparts, and four drafts led at 234.4 versus 223.5 tokens/s. Both passes are included.

## Longer drafts for edits

The second server allowed two, four, six and eight proposals without a restart. The default stayed at four for a single request. The first 12 Python functions motivated a test on 12 more functions. Each row counts both successful and unsuccessful answers. The rate includes the prompt and the first text delay. The six-draft timings for the additional functions use a [separate paired comparison](compare.html#xconfirm) added to the plan before those edits were generated.

| Greedy task | 4 drafts | 6 drafts | Gain at 6 | 95% paired interval | Sooner at 6 | Correct at both |
|---|---:|---:|---:|---:|---:|---:|
| 12 small edits | 236.2 | 243.5 | 3.1% | –0.7 to +7.4% | 7/12 | 9/12 |
| 12 Python functions | 264.0 | 285.2 | 8.0% | +5.3 to +10.5% | 11/12 | 11/12 |
| Same 12, reverse order | 261.7 | 284.3 | 8.6% | +6.0 to +11.0% | 11/12 | 11/12 |
| 12 additional Python functions | 258.2 | 272.6 | 5.6% | +2.5 to +8.1% | 9/12 | 6/12 |

Across the two distinct function sets the first paired passes averaged **261.0 versus 278.6 tokens/s**, a 6.7% throughput gain (4.7–8.6%). That is a 6.3% reduction in elapsed time, about **56 ms per edit**. The streaming rates were 299.1 and 322.0. Six drafts increased the mean step time from 12.46 to 13.95 ms but produced 4.52 tokens per step versus 3.76. This was enough to raise exact edits per minute from 47.8 to 51.1. Eight drafts reached 279.2 and 267.2 tokens/s on the two sets. There was no further gain.

The [code and story prefix control](compare.html#xgreedy) gave a different result. With identical text in all 24 cases, six drafts cost 1.8% on code generation and 9.5% on stories. Eight cost 10.6% and 20.0%. For the twelve complete greedy stories, the [second server](compare.html#xstories) reproduced the small benefit of **two** proposals, 175.2 versus 166.3 tokens/s. Every story finished sooner with identical text.

## Automatic draft length

The scheduler can choose a length based on recent progress within the request. It starts at four. After eight observations it estimates how often an engine step delivered at least three tokens. On less predictable passages it can shorten the next proposal. On highly predictable ones it can extend it. The [thresholds](PLAN.md) were fixed from the first experiment before testing it on 36 additional prompts. No task name, token identities or previous requests enter this choice.

| New greedy prompts | 4 drafts | Automatic | Gain | Sooner | Same output |
|---|---:|---:|---:|---:|---:|
| 12 Python edits | 258.2 | 267.0 | 3.4% | 9/12 | 12/12 |
| 12 code generations | 263.0 | 263.5 | 0.2% | 7/12 | 12/12 |
| 12 stories | 168.6 | 175.6 | 4.2% | 11/12 | 12/12 |
| All 36 | 228.5 | 233.6 | 2.2% | 27/36 | 36/36 |

Automatic selection saved 1.19 seconds over 55.30 seconds. The paired interval for the throughput gain was 1.1–3.3%. The measured gain fell below 3%. One code generation reached the 1,024-token limit in both configurations. With normal sampling on the [12 everyday prompts](compare.html#xnormal), the rate was 201.2 fixed and 200.7 automatic. Only six of those pairs matched. The optional `--drafts auto` remains experimental.

The seven [command-line checks](client.csv) returned the corresponding HTTP answers exactly. The client exercised each length, switched to automatic and returned to the four-draft default. The scheduler hook is local to the separate profile. The existing launchers and installed vLLM code stay unchanged. Live tests used the private, resource-limited instance. The optional launcher shares the tested server and client files. It was checked with a simulated systemd command and file hashes under the user account. It has not had a separate cold launch there.

## Time to first text

Single requests to the warm server used the full input every time. For each synthetic prompt length we kept the initial visit and measured three further trials. The table shows medians of the three. Prefill is part of the wait for first text. The timer excludes the shell, SSH, connection setup and startup.

| Input tokens | Engine prefill | First visible text |
|---:|---:|---:|
| 64 | 32.6 ms | 37.8 ms |
| 256 | 90.6 ms | 99.7 ms |
| 1,024 | 329.6 ms | 339.9 ms |
| 2,048 | 659.6 ms | 672.7 ms |
| 4,000 | 1,307.4 ms | 1,323.3 ms |

The first private launch reached HTTP health in 1,139.90 seconds and ran eight probes in another 16.61 seconds. The first probe took 13.47 seconds to display text. By the first recorded API-ready sample the systemd scope had accumulated 893 seconds with at least one task waiting on I/O. The smoke tests consumed this delay before the measured clients connected. The server ran at low priority with explicit disk bandwidth and operation limits while build jobs were active. These startup times describe that environment. They are unsuitable as estimates for idle storage.

The second private server reached HTTP health in 802.44 seconds. Warmup took 2.54 seconds, with the first probe showing text after 726 ms. The scope recorded 542 seconds of I/O stalls by the first ready sample. The storage cache, memory limits and other work differed between launches. The difference in startup time cannot be attributed to draft length. Both launches used zero scope swap. The optional client allows up to 30 minutes when waiting for startup. The second server used up to 6,529 MiB of device memory in the measured single-request runs. Its highest recorded temperature was 77.3 °C, with zero samples reporting thermal slowdown.

On the first server the device used about 6.3 GiB during short single-stream requests. The longest prefill and concurrency tests reached 7,201 MiB. The two passes with four clients reached a maximum recorded temperature of 78.8 °C. Thermal flags and host pressure varied. The GPU telemetry is for the whole device, sampled every half second.

## Serving multiple requests

Each pass used six groups of four prompts with all six orderings of one, two or four clients. Every client asked for the same 256-token greedy prefix across settings. The first server used four drafts for one request, three for two and two for three or four. The active count could drop during a group. This measures the combined scheduling policy.

| Clients | First pass, aggregate | Repeat, aggregate | Repeat, median per request | Repeat, median first text | Repeat, same as solo |
|---:|---:|---:|---:|---:|---:|
| 1 | 200.0 | 197.2 | 197.2 | 46.5 ms | 24/24 |
| 2 | 225.5 | 316.5 | 180.3 | 86.7 ms | 14/24 |
| 4 | 549.4 | 531.7 | 144.2 | 121.1 ms | 6/24 |

The speed columns are tokens/s. Four clients processed all 6,144 tokens in 11.55 seconds on the repeat, compared with 31.15 seconds sequentially. A single user waited longer. The very first pair waited up to 8.53 seconds for text, with 7.20 seconds of I/O stalls recorded during that block. The repeated pairs waited at most 165 ms. Even greedy text could change with concurrency. None of the aggregate rates represents the speed seen by one person.

[All runs](summary.csv) · [Paired totals](combined.csv) · [Individual requests](measurements.csv) · [Prior outputs](baseline.csv) · [Repeatability](repeat.csv) · [Startup](phases.csv) · [Warmup](warmup.csv) · [Prefill](lengths.csv) · [Concurrent requests](concurrent.csv) · [GPU telemetry](gpu.csv)
