# Reusing code that is already in the prompt

A language model can spend several forward passes suggesting a sequence of tokens already present in the input. Consider a request to change one default argument. Most of the returned function is unchanged. A search through the input can propose the existing code for the model to check, with no neural draft for that request.

[Protocol](PROTOCOL.md) · [Fixed inputs](tasks.json) · [Screen by task](screen_cases.jsonl) · [GPU hook](selector.py) · [Replay and analysis](results.py)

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
python3 -SB lookup/freeze.py
```

To reconstruct the input ID file, use `python3 -B lookup/deck.py --tokenizer "$TOKENIZER"` with the pinned [tokenizer metadata](../vocabulary/REPLAY.md#laptop-replay). References are never executed. Only the six request fields from [deck.py](deck.py) enter `lookup.json`.

For a new live run, read the [host requirements](../vocabulary/REPLAY.md#live-in-process-engine). This experiment uses one private engine with three captured draft lengths. The combined stage runs the length study first, then the copy trial. It needs the original GPU environment on the host. No service is installed or stopped.

```sh
python3 -SB lookup/stage_lookup.py /path/to/fresh-stage
# On the GPU host, in the staged directory
bash scope.sh "$BASE" --groups new-edits,edits,last --repeats 2 \
  --arms english@4,english@6,english+input@6,english+input@8 --check-terminal
```

The second study emits `copy/experiment.json`, `copy/prime.jsonl` and `copy/result.jsonl`. Both studies share the half-second GPU samples in the parent directory. Keep engine logs, checkpoints and environment links on the host.

The [original output projection control](ORIGINAL.md) has a separate launcher and includes a one-token baseline.
