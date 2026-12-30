# Longer conversations on one RTX 3060

Extract this extension into a new directory under the existing `qwen35` folder if it is not already installed. For example, the launcher should be at `~/qwen35/long/chat9.sh`.

Run these commands in two terminals logged in as the same user. This extension needs the prepared Qwen3.5-4B AWQ installation, its vLLM 0.36.0 virtual environment, headers, compiler cache and a systemd user session. It shares those resources with the parent directory. Run one model server at a time.

```bash
cd ~/qwen35/long
bash chat9.sh demo
```

```bash
cd ~/qwen35/long
python3 -SB status9.py demo --wait --memory
python3 -SB ask9.py demo --chat --gaps
```

In chat, enter one question per line. Earlier turns stay in the client until you exit with Ctrl-D or type `:reset`. The server holds a prefix cache in GPU memory until blocks are reused or the server stops. Clearing turns changes what goes in the next request. It does not flush the server.

For a document, supply a local UTF-8 text file. The client reads the file once. Restart the client after changing it.

```bash
python3 -SB ask9.py demo --context README.md --chat --gaps
```

Use `--interactive` in place of `--chat` for independent questions with the same document. To send one question, pipe the question to the client.

```bash
printf '%s\n' 'Summarise this document in three sentences.' | python3 -SB ask9.py demo --context README.md --gaps
```

Input, template, previous turns and reply all share a 131,072-token window. The usual answer limit is 1,536 tokens. Use `--long` for 8,192 or `--max-tokens N` to set your own budget. `--gaps` shows input size, reused input and pauses between pieces of text. Reserve space for the reply when sizing your input. If an input is too large, reduce the file, choose a smaller output cap or reset a conversation. A rejected turn leaves the previous history intact. Long new inputs can take over a minute before the first word appears. Follow-ups can reuse only an identical starting sequence while it is still cached.

The GPU needs to be free. If the server is still preparing its first requests, wait for the readiness check in the second terminal. This can take longer on a new installation.

Normal requests use four draft proposals and block verification with Sprint's approximate output scores. The optional `--drafts` settings are `2`, `3`, `4`, `6`, `8` and `auto`. Leave off `--quick` and `--raw` for everyday use. These modes relax verification and can repeat paragraphs. Use `--temperature 0` for greedy decoding. Use `--edit 'instruction'` with one Python function on standard input to request a suggested edit. Check the result before applying it.

Stop the loopback-only server and release the GPU from the same directory.

```bash
bash stop.sh demo
```

See [sources and terms](../rtx3060/qwen35/warm/SOURCES.md).
