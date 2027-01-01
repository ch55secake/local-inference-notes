# Local Inference Notes

How quickly can **Qwen3.5-4B AWQ** answer on a **12 GiB RTX 3060**? We timed one request at a time on vLLM 0.36.0 and saved the replies so you can check the answers behind the numbers.

[Explorer](index.html) &nbsp; · &nbsp; [Results](RESULTS.md) &nbsp; · &nbsp; [Nine papers](paper/README.md) &nbsp; · &nbsp; [Setup](#what-to-try)

## Two long chats on one GPU

We replayed 32 follow-ups on two 65K logs with identical input histories. Extending cache priority to longer prompts and keeping a checkpoint near the latest question cut total reply time from **165.24 to 85.97 seconds**.

[![Three cache policies on 32 returns. Waiting for text fell from 90.44 to 10.87 seconds. Generation after that took about 75 seconds in all three runs.](explorer/returns.svg)](midrange/fixed_summary.csv)

The chart excludes both first reads. All 18 ticket lookups passed, including the two initial questions. Ten of 16 ungraded writing replies changed. [Read Note 9](pdf/09-chat-checkpoints.pdf) · [Check every prompt](midrange/fixed_commands.csv)

**Past 70K tokens per chat**, two consecutive switches stalled for about 37 seconds each. Using a smaller attention buffer freed room for more cached tokens. In this separate test the last six replies took **1.10 seconds instead of 74.97**. All 40 replies matched between runs. Peak memory rose by 6 MiB. [Compare the six switches](index.html#later-turns) · [See the paired results](midrange/return91_pairs.csv)

## What to try

| If you want to… | Start here | What we measured |
|---|---|---|
| Chat normally | [Keep the client open](rtx3060/qwen35/stride/CHAT.md) | [203 tokens/s](rtx3060/qwen35/stride/README.md#ordinary-chat) including the wait across 30 warm replies |
| Keep two long chats open | [Return 91](midrange/RETURN91.md) | [All 40 replies matched](midrange/README.md#six-more-switches). Only 422 MiB of VRAM remained free |
| Switch between two 65K projects | [Last Step](midrange/LASTSTEP.md) | [14 returns in 14.56 s](midrange/README.md#keeping-both-files-without-a-larger-cache), down from 111.99 s |
| Work on one large file | [Read while typing](midrange/PRELOAD.md) | A 65K read still took 33 s. After 38 s of typing, text appeared 90 ms after Enter |
| Edit a Python project | [Put likely edits last](midrange/ORDER.md) | Nine planned changes took 24.76 s, down from 138.14 s. Two other answers became wrong |
| Make a small function edit | [Reuse unchanged code](lookup/EDITOR.md) | [50 of 64 edits](lookup/WIDE.md#all-64-functions) matched the intended result |

The chat server uses normal block verification with approximate output scores. It can change answers. Check generated code before using it. [See a fast but incorrect reply](midrange/README.md#switching-between-code-questions-and-edits) · [Compare the output layers](projection/README.md)

## Reproduce the results

**On a laptop**, open `index.html` in a browser from a local checkout. The charts and [individual replies](explorer.html) work offline. Python 3.11+ and Bash can replay the evidence without a GPU.

```sh
python3 -SB scripts/verify.py
```

To create an offline kit with PDFs, client ZIPs and checksums, run `python3 -SB scripts/export_kit.py ../inference-kit` from a clean checkout. Choose a new destination.

**On a prepared Linux GPU host**, follow the [client setup](RESULTS.md#on-the-gpu-host). You need the matching environment and model. The repository contains no weights.

[All studies](RESULTS.md#study-index) · [Experimental protocols](midrange/PROTOCOL.md) · [Hardware and model fit](hardware/README.md) · [Sources and licenses](rtx3060/qwen35/warm/SOURCES.md) · [Provenance](provenance/README.md)

**Author** &nbsp; ch55secake &nbsp; · &nbsp; **Research assistance** &nbsp; Codex
