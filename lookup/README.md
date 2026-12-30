# Reusing code that is already in the prompt

A language model can spend several forward passes suggesting a sequence of tokens already present in the input. Consider a request to change one default argument. Most of the returned function is unchanged. A search through the input can propose the existing code for the model to check, with no neural draft for that request.

[Protocol](PROTOCOL.md) · [Fixed inputs](tasks.json) · [Screen by task](screen_cases.jsonl) · [GPU hook](selector.py) · [Replay and analysis](results.py)

[Paper](../pdf/03-source-proposals.pdf) · [Original output head](ORIGINAL.md) · [Go and JavaScript](WIDE.md) · [Edit terminal](EDITOR.md) · [First differing token](../explorer.html#single/2/183)

## Same answers in less time

[![Four proposal sources. On two passes through 24 new functions, the input-adapted neural draft took 35.42 seconds. Native GPU lookup took 27.75 and weighted lookup took 27.21.](../explorer/copy.svg)](../explorer.html#copy/1)

**Start with native GPU lookup for small edits.** On two passes through 24 new Python functions it took 21.6% less time than an input-adapted neural draft at the same proposal length. The custom weighted kernel saved 23.2%. The measured difference between those two copy rules was small enough to leave the winner uncertain.

All four settings returned exactly the same 13,354 token IDs and stopped naturally. The [source functions](tasks.json) came from this project. Each type of edit accounts for six of them. The measured commands used vLLM 0.36.0, Qwen3.5-4B AWQ, Sprint output scoring, greedy decoding and one active request on a 12 GiB RTX 3060. Both copy rules use the existing GPU history inside the same engine. The neural model stays in memory throughout.

| Change tested | Seconds | Pairs faster | Time saved | 95% interval |
|---|---:|---:|---:|---:|
| Neural four to weighted eight | 52.06 → 27.21 | 48/48 | 47.7% | 43.6 to 51.2% |
| Input-adapted eight to native eight | 35.42 → 27.75 | 48/48 | 21.6% | 17.4 to 25.5% |
| Input-adapted eight to weighted eight | 35.42 → 27.21 | 48/48 | 23.2% | 18.7 to 27.6% |
| Native eight to weighted eight | 27.75 → 27.21 | 26/48 | 2.0% | −2.6 to 5.6% |

The third row is the [primary comparison](PROTOCOL.md). The two passes are resampled together for each function. Including proposal selection and cleanup changed the saving to 22.4%. Removing the two pairs with major page faults gave 22.7%. Both passes separately saved just over 23%. Median first visible text was 112.9 ms with the neural draft and 111.9 ms with weighted lookup. The weighted rate of **491 tokens/s** includes the wait. The **630 tokens/s** streaming rate starts with the first token. Neither is a general chat rate.

On the three earlier 24-function panels, switching from the adapted neural draft to weighted copy at eight saved 21.7%, 22.7% and 24.7%. The endpoints of all 12,824 GPU copy rounds across all panels matched [CPU replay](rounds.csv). All 768 requests are included in the [summary](summary.csv). Four warmup calls took 64.2 seconds, including first use of each lookup kernel. The card peaked at 11,541 MiB with the other service still resident. Allocation increased by 5,012 MiB over the initial reading.

## Which part got faster?

In the [preview edit](../explorer.html#copy/1/118), the instruction asks for a limit of 54 in place of 72. The first changed digit is token 118. The reconstructed proposal offers `7` and the target returns `5`. Select **Next correction** to see `2` give way to `4`. The candidate IDs are reconstructed on the laptop using the public prompt and previously verified tokens. The [replay](../explorer/blocks.py) checks that every proposed prefix agrees with the recorded output up to the last ID in the block. Rejected tokens were never logged by the GPU.

Both eight-proposal routes made about the same number of verification calls. The input-adapted neural run used 1,832 rounds, averaging 15.96 ms between output blocks. Weighted lookup used 1,794 at 11.78 ms. Of the 8.21 seconds saved, **7.58 seconds came from shorter gaps**, 0.53 seconds from fewer rounds and 0.10 seconds from the first token and tail. This is an accounting of the recorded event times. It cannot assign costs to individual GPU kernels.

The [calculation](factors.py) separates the total duration into the wait for the first token, the number of subsequent outputs times the mean interval, and cleanup after the final output. We multiply the difference in counts by the average interval across the two routes. We multiply the difference in intervals by the average count. These add to the exact change in streaming time. This breakdown and the split by edit type are exploratory.

## The same seven failures

The model made all six deletions exactly, five of six literal changes, five of six insertions and **one of six renames**. In [one rename](../explorer.html#copy/2), it renamed a different parameter. In [another](../explorer.html#copy/5), it changed dictionary keys that should have stayed fixed. The judge requires the full expected text after trimming outer whitespace. It never executes a reply. Open [the paired answers](../explorer.html#copy/1) and choose **Only missed edits** to inspect the differences.

Use [the terminal](../vocabulary/TERMINAL.md#copy-a-likely-continuation-for-edits) with `--interactive --copy native` to try an edit. The flag is specific to the separate foreground experiment. Ordinary chat and new code use the neural route. The input rarely supplies long runs of the answer to a new programming problem, as the screen below illustrates.

[Timings](summary.csv) · [All comparisons](paired.csv) · [Subsets](cohorts.csv) · [Time breakdown](factors.csv) · [Per function](choice.csv) · [Raw requests](data/result.jsonl) · [Card readings](gpu.csv)

## Offline screen

The [simulator](policy.py) starts with the first generated token. At each step it proposes up to eight IDs, advances through all matches and consumes the next verified token when available. The proposal never sees an unverified answer token. These are counts of hypothetical rounds conditional on previously generated answers. They do not measure speed or decide what a different generation run would say.

| Earlier task | Requests | Native rounds | Weighted rounds | Ideal rounds |
|---|---:|---:|---:|---:|
| First edits | 24 | 747 | 707 | 627 |
| Instructions last | 24 | 879 | 801 | 687 |
| New edits from the first study | 24 | 757 | 696 | 586 |
| Writing new code | 12 | 6,275 | 9,315 | 1,070 |

The [full screen](screen.csv) covers 108 fixed answers, six widths and four policies. Native looks for the longest matching suffix of length 1 through 5 anywhere in the visible history. Prompt restricts that search to the input. Weighted assigns eight points to a matching most recent token, six to the next two and two to each of the other nine. It prefers the rightmost tie. Follow breaks ties by distance to the previous alignment first. At eight proposals it saved only eight more rounds across the three edit panels. We kept the existing weighted kernel.

## Reproduce

From the repository root, with Python 3.11 or newer, run the offline checks. The optional last command requires the original Git history. The ZIP already includes all 24 inputs, expected text and their hashes.

```sh
python3 -SB lookup/deck.py
python3 -SB lookup/simulations.py
(cd lookup && python3 -SB -m unittest test_lookup)
python3 -SB lookup/results.py
python3 -SB lookup/factors.py
python3 -SB lookup/freeze.py
```

To reconstruct the input ID file, use `python3 -B lookup/deck.py --tokenizer "$TOKENIZER"` with the pinned [tokenizer metadata](../vocabulary/REPLAY.md#laptop-replay). References are never executed. Only the six request fields from [deck.py](deck.py) enter `lookup.json`.

Rebuild the copy view's observed token labels with `python3 -B explorer/blocks.py --tokenizer "$TOKENIZER"`. The normal offline replay checks that these labels reconstruct every rendered input and output in the interactive comparison. It needs no tokenizer files.

For a new live run, read the [host requirements](../vocabulary/REPLAY.md#live-in-process-engine). This experiment uses one private engine with three captured draft lengths. The combined stage runs the length study first, then the copy trial. It needs the original GPU environment on the host. No service is installed or stopped.

```sh
python3 -SB lookup/stage_lookup.py /path/to/fresh-stage --sampling
# On the GPU host, in the staged directory
bash scope.sh "$BASE" --groups new-edits,edits,last --repeats 2 \
  --arms english@4,english@6,english+input@6,english+input@8 --check-terminal
```

The second study emits `copy/experiment.json`, `copy/prime.jsonl` and `copy/result.jsonl`. Move copies of these files into `lookup/data/`. The optional `--sampling` argument also runs the [writing study](../sampling/README.md). All studies share the half-second GPU samples in the parent directory, archived under `vocabulary/data/lengths/`. Keep engine logs, checkpoints and environment links on the host.

The [original output projection control](ORIGINAL.md) has a separate launcher and includes a one-token baseline.
