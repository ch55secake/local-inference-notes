# Ask while a file loads

Use this optional client when you already know which file to attach and still need to compose the question. It works on the same single-user server as Focus Fast. The model and verification settings are unchanged. This read can use the whole GPU. It adds **one local request per chat** if you spend more than about 150 ms on the first line.

From the directory containing the extracted client, start the server in one terminal.

```sh
cd ~/qwen35/focus-ready
python3 -SB temperatures.py --serve demo
```

Then wait for the model to load in a second terminal. Substitute the path to a UTF-8 file you want to discuss.

```sh
cd ~/qwen35/focus-ready
python3 -SB status9.py demo --wait --memory
python3 -SB ask9.py demo --chat --context project.txt --keep-file --preload --gaps
```

Start typing when the prompt appears. You can press Enter at any time. If the first read is underway, the client finishes it before sending your question. The time reported for the question includes this remaining wait. The preload duration overlaps typing, so adding it to the response time would count part of the read twice.

- The extra request appends a short instruction to the attached text and generates at most one token. The client discards it. It never enters your chat history.
- The client sends the complete attachment with your real question. Reuse depends on the server finding an exact token prefix in its cache. A missing entry costs another read.
- The first file read begins automatically with `--preload`. Leave the flag off for an immediate question, an already loaded file or a busy server. It defaults to off. The option requires `--chat`, `--context` and normal verification.
- This option acts once when the chat opens. A changed `:reload` clears the history. A new read starts with your next question. The old attachment never replaces the new one.
- Press Ctrl-D to close the chat. Stop the server with `bash stop.sh demo` in the client directory.

## Other uses

See [Focus Fast](FAST.md) for editing and two-file chat. In that guide use the directory `focus-ready` for this version.
