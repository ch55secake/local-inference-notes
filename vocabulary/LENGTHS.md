# Longer proposals after including prompt tokens

Written on 30 December 2026 after the first two archived edit groups and before testing changes to the draft length with an adaptive vocabulary. This is a follow-up to [the shortlist experiment](PROTOCOL.md).

## Motivation

At four drafts the 48 archived edit requests took 3,121 verification rounds with the English list. Reserving 256 rows of that list for prompt tokens reduced this count to 2,419, close to the unrestricted minimum of 2,345. The old list left little to gain beyond six drafts. The higher acceptance rate after adding source tokens could change this tradeoff.

## Planned test

Use one serial engine and the English list. Test four settings on the same prompts with the same target, sampler, prompt and token limit.

| Setting | Role |
|---|---|
| English, four proposals | Original general setting |
| English, six | Existing edit setting |
| English plus input, six | Isolate prompt adaptation at the edit setting |
| English plus input, eight | Measure a longer window with adaptation |

Start with the 24 new function edits from the first study. Repeat them with a change of order. Use both archived sets as secondary panels. They include related source functions in two instruction placements. Keep the panels separate and cluster repetitions by prompt. None of these cases are fresh relative to selecting the follow-up study.

The principal contrast compares the existing six-draft setting with eight using input adaptation. Report all comparisons, including exact reply and token equality, time to first visible text, pooled elapsed time, streaming throughput, exact edits, aggregate verification count and faults. A positive result requires lower elapsed time and no missing exact edits. A marked change of output must be visible alongside any gain. The proposed implementation does not change the full-width verifier.

The scheduler can capture three query lengths. Only one request is submitted at a time. Any mismatch in scheduled length, token counts or prompt hash invalidates the affected comparison. The benchmark uses a separate GPU process with a hard allocator cap and a short context. If the experiment cannot run there, keep the failure and distinguish a narrower comparison. A separate run with a much smaller mixed vocabulary can explore projection cost. That comparison will have a different engine lifetime.

```sh
python3 -SB vocabulary/stage.py /fresh/stage --only english
# In the new stage on the GPU host
bash scope.sh "$BASE" --groups new-edits,edits,last --repeats 2 \
  --arms english@4,english@6,english+input@6,english+input@8 --check-terminal
```

A 1,536-token context covers the three edit panels. The full set of everyday prompts requires a larger context. The allowance for captured batch sizes is unrelated to the number of simultaneous requests.

The final flag runs five separate [terminal](TERMINAL.md) checks after measurement. They exercise a chat request, two edit lengths, original code and a repeat of the chat request. Their outputs go to `terminal.json`. They do not enter any timing table.
