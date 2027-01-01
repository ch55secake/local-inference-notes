# Two large files on a 12 GiB RTX 3060

This version gives vLLM 90% of GPU memory. It uses the same Qwen3.5-4B AWQ model, BF16 attention, Sprint4 scoring and normal verification as Focus Ready. It targets a dedicated, single-user GPU with the prepared vLLM 0.36.0 environment in `~/qwen35`. It does not download weights.

In a test switching between two 65K copies of a Python project, the two first reads took 66 seconds together with either setting. The next 14 commands took 112 seconds at 88% and 14.5 seconds at 90%. At 32K and 49K neither run needed a full reload. The 90% setting left as little as **428 MiB free** on the test GPU. Stop any other model server first. Keep the 88% client for a GPU that needs more room.

## Start a server

Extract `pool90.zip` under `~/qwen35`. The parent directory supplies the model, virtual environment, headers and compiler cache. In one terminal run

```sh
cd ~/qwen35/pool90
sha256sum -c --quiet SHA256SUMS
python3 -SB temperatures.py --serve demo
```

Leave that terminal open. In a second terminal run

```sh
cd ~/qwen35/pool90
python3 -SB status9.py demo --wait --memory
python3 -SB ask9.py demo --chat --gaps
```

For a file chat, press Ctrl-D to close the first chat and start another. Replace the sample path with your own UTF-8 file.

```sh
python3 -SB ask9.py demo --chat --context samples/project-65536.txt --keep-file --gaps
```

- To alternate between files, open a second terminal chat with another attachment on the same server. Submit one turn at a time. Use `:reset` to clear the conversation or `:reload` to read an edited file.
- Add `--preload` to start reading the file while you type. If you send the first question within 150 ms, the client usually skips the extra read. Otherwise the GPU can be busy for the full prefill time. The client discards one generated token and sends your full question when the read finishes.
- To try a function edit, use `python3 -SB try_edit.py demo --size 65536 --drafts 13`. [The editing guide](FAST.md) includes an example that reads a function from standard input. Use `~/qwen35/pool90` as the working directory throughout.
- Press Ctrl-D to leave a chat. Stop the server with `bash stop.sh demo` in the same directory.

## How to interpret a fast answer

The request limit is 131,072 tokens including input, history and output. The larger cache can keep two file prefixes available between requests. It does not guarantee space for two growing conversations.

Verify answers against the source and test code before using it. All 48 replies in the first comparison matched between memory settings, including errors. Only 16 of 24 questions and 12 of 24 edits matched the references. In a separate test even a greedy answer could change between a fresh read and a cache hit. The CPU text cache and the model's state cache are separate. Sprint4 uses approximate output scores.
