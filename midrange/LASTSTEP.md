# Switching between two large files

This client keeps the 88% memory setting of Focus Ready. During the final part of prompt processing it gives the cache pages for two open files another turn at the back of vLLM's eviction queue. All pages remain evictable. The server still checks the complete prefix. The change affects the priority of existing pages and never supplies an answer.

With two isolated copies of a 65K Python project on one 12 GiB RTX 3060, the first two reads took 66 seconds combined. The next 14 commands took **14.56 seconds**, down from 111.99 seconds with Focus Ready. All 48 replies across the three file sizes matched the original run. Peak sampled memory was 11,251 MiB. The terminal commands include Python startup, reading the attachment and waiting for generation. The benchmark records the hardware checks between commands separately.

Use this on a prepared Linux host with the Qwen3.5-4B AWQ model, vLLM 0.36.0, Sprint4 scoring and BF16 attention. The package includes no weights. Stop other inference servers before starting it.

## Start a server

Extract `laststep.zip` under `~/qwen35`. The parent directory supplies the model, virtual environment, headers and compiler cache. In one terminal run

```sh
cd ~/qwen35/laststep
sha256sum -c --quiet SHA256SUMS
python3 -SB temperatures.py --serve demo
```

Leave that terminal open. In a second terminal run

```sh
cd ~/qwen35/laststep
python3 -SB status9.py demo --wait --memory
python3 -SB ask9.py demo --chat --gaps
```

For a file chat, press Ctrl-D to close the first chat and start another. Replace the sample path with your own UTF-8 file.

```sh
python3 -SB ask9.py demo --chat --context samples/project-65536.txt --keep-file --gaps
```

- To alternate between files, open a second terminal chat with another attachment on the same server. Submit one turn at a time. Use `:reset` to clear the conversation or `:reload` to read an edited file.
- Add `--preload` to start reading the file while you type. If you send the first question within 150 ms, the client usually skips the extra read. Otherwise the GPU can be busy for the full prefill time. The client discards one generated token and sends your full question when the read finishes.
- To try a function edit, use `python3 -SB try_edit.py demo --size 65536 --drafts 13`. [The editing guide](FAST.md) includes an example that reads a function from standard input. Use `~/qwen35/laststep` as the working directory throughout.
- Press Ctrl-D to leave a chat. Stop the server with `bash stop.sh demo` in the same directory.

## How to interpret a fast answer

The request limit is 131,072 tokens including input, history and output. The new priority rule can keep two file prefixes available between requests. It does not guarantee space for two growing conversations.

Verify answers against the source and test code before using it. All 48 replies in the first comparison matched between the two priority settings, including errors. Only 16 of 24 questions and 12 of 24 edits matched the references. In a separate test even a greedy answer could change between a fresh read and a cache hit. The CPU text cache and the model's state cache are separate. Sprint4 uses approximate output scores.
