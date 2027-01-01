# Switching between two long chats

For one person alternating between two terminal conversations. Start one server and open two clients. Send one question at a time.

The server runs Qwen3.5-4B AWQ through vLLM 0.36.0 with a BF16 cache. Use a dedicated 12 GiB GPU. The measured launch on Rake used up to **11,495 MiB**, leaving 428 MiB free. This package needs the existing weights, Python environment, headers and engine cache in `~/qwen35`. It contains no weights and downloads nothing.

## Start the server

Extract `prior90.zip` under `~/qwen35`. Stop any other model server first. Leave this terminal open.

```sh
cd ~/qwen35/prior90
sha256sum -c --quiet SHA256SUMS
python3 -SB temperatures.py --serve demo
```

In a second terminal, wait for the server and open the sample project.

```sh
cd ~/qwen35/prior90
python3 -SB status9.py demo --wait --memory
python3 -SB ask9.py demo --chat --keep-file --context samples/project-65536.txt --gaps
```

Try asking for the default value of the timeout argument to `request` in `rtx3060/qwen35/warm/messages.py`. Then in a third terminal, repeat the chat command in the same directory with your own UTF-8 file. Let each answer finish before switching.

- Check the number of reused tokens printed on each return. Each first read can still take about 33 seconds at 65K on Rake.
- Add `--preload` to have the server read the file while you type. It may generate one discarded token. Ordinary conversation needs only `python3 -SB ask9.py demo --chat --gaps`.
- Type `:reload` to read a changed attachment. A change clears the conversation. Use `:reset` to clear the conversation while keeping the attachment. Either operation can lead to a slower read.
- The [editing guide](FAST.md) covers optional proposals copied from the source. Check the actual edits before using them.
- Leave each client with Ctrl-D. Run `bash stop.sh demo` from this directory to release the GPU.

## What the change does

On the first read, the server gives priority to the file boundary. On later messages, it looks near the end of the new question. The Qwen template used here adds a four-token marker that disappears when the answer enters history. The worker looks for a checkpoint before that marker. If it does not see the expected marker, it skips the new selection. All blocks remain evictable. vLLM still checks the token prefix.

In one run with two 65K release logs, both initial reads took **66.45 seconds together**. The next 32 requests took **85.64 seconds**. All began showing text within 801 ms. All 18 ticket checks passed. The 16 writing answers were timed without grading. One differed from the version that could select a point inside the marker. Both settings use normal block verification and Sprint4's approximate output scorer.

These observations cover two synthetic logs on one GPU. The 90% allocation leaves little headroom. At the end of the run only one of the two paths remained. Priority updates stop above 73,728 input tokens. The 131,072-token limit for one request includes input and generated output. Reloads, changed answers and errors are still possible.
