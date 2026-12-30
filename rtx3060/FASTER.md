# Faster vLLM profiles for Rake’s RTX 3060

For new code, start **`bash quick.sh generate demo`** on Rake in `$HOME/qwen3`. It keeps the original 4B verifier and compresses the model that proposes tokens. Across two runs of 12 fresh coding prompts, all 24 requests finished sooner than with the previous EAGLE-3 setup. Every full reply was identical between the two configurations.

For edits returning a mostly unchanged snippet, start **`bash quick.sh native demo`**. This selects the built-in 31-token lookup. It completed the six held-out code changes in 2.54 seconds in both orders. The plain server took 23.52 seconds. All six edits matched both the requested code and the plain replies.

[Run a profile](FASTER-REPLAY.md) · [Tuning results](TUNING.md) · [How the tests work](METHODS.md) · [Timings](speed-sweep.csv) · [Raw responses](results/)

## New code on prompts held out from tuning

The 12 requests cover six Python, three Rust and three TypeScript tasks. Each row is the sum of 12 sequential local requests to a warm server. The first order starts with Python. The reverse order starts with Rust and TypeScript. Median decode rates exclude the wait for the first token. Effective rates include that wait.

| Profile | Seconds | Decode tok/s | Effective tok/s | Tokens | Identical to previous draft |
|---|---:|---:|---:|---:|---:|
| Plain 4B | 32.61 | 103 | 101 | 3,305 | 7/12 |
| Previous EAGLE-3 | 21.37 | 164 | 154 | 3,299 | 12/12 |
| Compressed EAGLE-3 | 17.57 | 205 | 188 | 3,299 | 12/12 |
| Previous EAGLE-3, reverse | 21.46 | 164 | 154 | 3,299 | 12/12 |
| Compressed EAGLE-3, reverse | 17.10 | 206 | 193 | 3,299 | 12/12 |

The compressed draft saved **17.8% in the [first order](pairs-holdold-holdfast.csv)** and **20.3% in the [reverse order](pairs-holdoldb-holdfastb.csv)**. The groups were run on the same GPU at its stock settings, with CPU builds and disk activity varying in the background. This is a repeat on the same twelve tasks. It does not double the number of independent prompts.

Relative to [the plain server](pairs-holdbase-holdfast.csv), the first run saved 46.1% of total time. The seven identical replies in that comparison took 7.92 seconds instead of 14.86. The other five answers changed when speculation was enabled. One Python task hit its 640-token ceiling in every configuration. It remains in the totals. No generated code was executed.

On the earlier [11-prompt Python comparison](pairs-qe3b-holdcal.csv), the same launcher measured 219 tokens/s and 9.11 seconds at the reduced memory setting. With the larger reservation during tuning it measured 221–222 tokens/s and 9.05–9.06 seconds. Both measurements used the same [113 MB draft](results/pack-facts.json). The old one was 437 MB. The 60% profile peaked at [6,083 MiB of total device memory](load.csv) during the new-code measurements.

## Editing supplied code

The six [held-out edits](transfer.json) include replacing values, renaming variables, deleting an assertion and inserting a guard. They returned 2,240 tokens in total. The initial 12 prompts returned 2,276 tokens. The held-out snippets are longer on average, so there are fewer interruptions to copying. Both faster profiles use the same original 4B verifier and a 60% GPU memory setting.

| Profile | Original 12 edits | Six new edits | New edits vs plain | Correct new edits |
|---|---:|---:|---:|---:|
| Plain 4B | 23.58 s | 23.52 s | 1× | 6/6 |
| Built-in lookup, 31 tokens | 3.54 s | 2.54 s | 9.26× | 6/6 |
| Built-in, reversed groups | 3.57 s | 2.54 s | 9.27× | 6/6 |
| Alignment with gaps, 31 tokens | 3.09 s | 2.59 s | 9.08× | 6/6 |
| Alignment, reversed groups | 3.09 s | 2.48 s | 9.47× | 6/6 |

The original control ran with the earlier 78% reservation. All held-out edit rows, including their plain control, use 60%. The earlier 12-token setting took 4.71 seconds on the original 12 prompts. Switching to native 31-token lookup saved [25%](pairs-qleanb-holdnative.csv) and the custom method saved [34%](pairs-qleanb-holdedit.csv). The [built-in method](pairs-holdplain-holdnative.csv) and [custom implementation](pairs-holdplain-holdedit.csv) each reproduced every reference reply. On the original 12 tasks that includes the previous typo, so the corresponding score is 11/12 for every profile.

The custom method was [13% quicker](pairs-holdnative-holdedit.csv) than native lookup on the initial 12. Across the six new edits the [first comparison](pairs-holdnative-holdedit.csv) and [repeat](pairs-holdnativeb-holdeditb.csv) went in opposite directions. Average elapsed time was essentially tied at 2.54 seconds. The gap-aware version needed 103 streamed events, down from 106. In one run, the first token of the deletion request took an extra 122 ms. The native method is the simpler starting point. The optional `bash quick.sh edit demo` profile is useful for testing the alignment approach on a particular workload.

The first native run on the new edits delivered a median of 1,400 tokens/s during decode. Including the wait for every first token, the effective rate was 882 tokens/s. A rewrite, new function or small diff may contain little text to copy. For example, built-in 31-token search took 9.01 seconds on the first six new functions, compared with 3.70 seconds for the compressed draft.

## Optional faster copy

The `head8` profile changes the final output projection on a separate copy of the 4B model. This trial used the same compressed draft. It took [16.33 seconds](pairs-holdfast-holdhead.csv) at 78% memory and [16.27 seconds](pairs-holdfastb-holdheadb.csv) with the reverse order at 60% memory. Both versions returned [the same text](pairs-holdhead-holdheadb.csv) as each other. Compared to the unchanged verifier with the compressed draft, it saved 5–7% but changed three of twelve replies. In the direct 60% comparison the nine identical replies took 9.80 seconds instead of 10.92. The faster copy needs about 3.05 GB of additional SSD space. It remains available as a separate option.

## What the result means

Existing sessions benefit most when the server stays warm. Starting a new process includes Python startup, loading model weights and preparing GPU execution. Those costs are excluded from the request totals and can dominate a one-off call. On this machine, compilation could be reused after the first run. Simultaneous builds made model loading and initial response time variable.

These timings measure a local model returning code. They exclude editing files, running tests and recovering from incorrect solutions. A full coding agent may spend most of its time elsewhere. Results on this 4B model do not establish a speedup for a different model, inference service or complete engineering task.

After recording the measurements we shut down the test servers and removed the temporary endpoint files.
