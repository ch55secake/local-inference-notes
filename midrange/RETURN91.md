# Keep two long conversations open

Use one server, two terminals for chat and one request at a time. Each terminal keeps its own history. This client is tuned for large attachments that stay open as you ask follow-up questions.

On two synthetic 65K release logs, all 40 replies matched the preceding 90% setup. The first reads took 67.08 seconds together. The last six switches took 1.10 seconds together. The test scored 24 ticket lookups and left 16 writing replies ungraded. The measured peak was 11,501 MiB with 422 MiB free.

## Before you start

Use an otherwise free 12 GiB card. The 91% setting leaves little spare GPU memory. This is the fraction requested by vLLM. It does not cap the total memory of the server. Each new 65K file can take about 33 seconds to read on the test machine.

The measured installation uses Qwen3.5-4B AWQ, vLLM 0.36.0, a BF16 attention cache and a Linux systemd user session. The parent directory `~/qwen35` supplies `models`, `.venv`, `headers` and `engine-cache`. The client archive contains the runtime changes and sample inputs. It downloads nothing.

If the client is already installed on Rake, skip extraction. Otherwise extract `return91.zip` under `~/qwen35` into a new directory. In a source checkout, build the archive with `python3 -SB scripts/export_long.py ../return91.zip --return91`.

## Start the server

Run this in a terminal on the GPU host. Leave it open.

```sh
cd ~/qwen35/return91
sha256sum --quiet -c SHA256SUMS
python3 -SB temperatures.py --serve demo
```

When the server is ready, start the first conversation from another terminal.

```sh
cd ~/qwen35/return91
python3 -SB status9.py demo --wait --memory
python3 -SB ask9.py demo --chat --keep-file --context samples/project-65536.txt --gaps
```

Ask “What is the default value of the timeout argument to request in rtx3060/qwen35/warm/messages.py?” The expected value is `120`.

Start a second chat with the same command and a different UTF-8 attachment. Wait for each reply to finish before switching. Watch the reported reuse count on return. If it drops to zero, the server has read the prompt again.

## Everyday use

- For ordinary chat use `python3 -SB ask9.py demo --chat --gaps`.
- To begin reading the file while you type, add `--preload` to a file chat. It can spend one extra request and one discarded token.
- Type `:reload` after changing a file. A change clears the chat. Type `:reset` to clear history while keeping the attachment.
- For edits see [the editing guide](FAST.md). Review the resulting code.
- Leave each chat with Ctrl-D. In the same directory run `bash stop.sh demo` to release the GPU.

## How it works

The server uses a smaller temporary attention buffer and puts the recovered space into the cache. It processes two key and value heads at a time. Each query still attends to the whole live sequence.

The Qwen template ends a question with a four-token marker that disappears from history. The worker looks for an existing checkpoint before that marker. It tries to retain two attachment histories. It can fall back to an earlier checkpoint when the preferred one is missing or when the cache key depends on a later token. vLLM still validates every hit. Either attachment can be evicted.

Priority updates apply to eligible inputs from 16,384 through 73,728 tokens. The 131,072-token limit covers one request including output. Two large chats need room for both histories and intermediate states. These figures do not guarantee that both will stay in memory.

Normal verification checks proposed tokens against Sprint4’s approximate output scores. Answers can differ from the original checkpoint, and a fast reply can still be wrong.
