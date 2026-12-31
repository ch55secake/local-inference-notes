# Focus Fast

Edit a Python function with 32K–65K tokens of reference text, or alternate between two file chats. This is a private, single-user client for the pinned vLLM 0.36.0 installation with Qwen3.5-4B AWQ. It uses BF16 attention and Sprint4 scoring on one 12 GiB RTX 3060. Input, history and output share a 131,072-token window.

## Start the server

Extract `focus-fast.zip` beside the other clients under `~/qwen35` on the prepared GPU host. The parent directory supplies the model, Python environment, headers and compiler cache. Stop the previous model server first. Leave this terminal open.

```sh
cd ~/qwen35/focus-fast
python3 -SB temperatures.py --serve demo
```

The foreground supervisor reads the NVIDIA, k10temp and NVMe sensors. Its test cutoffs are GPU 80°C, CPU 84°C and NVMe 70°C. Check readiness and try a bundled edit from another terminal.

```sh
cd ~/qwen35/focus-fast
python3 -SB status9.py demo --wait --memory
python3 -SB try_edit.py demo --size 65536 --drafts 13
```

## Edit a function

Send one function on standard input. The context file supplies background. The client prints a suggestion and leaves your files alone.

```sh
python3 -SB ask9.py demo --context project.txt --source-drafts --drafts 13 \
  --edit 'Change the default timeout to 20 seconds.' --gaps < function.py
```

* With `--source-drafts`, seven proposals are the default. The first neural prediction helps choose between weak matches in the input.
* Adding `--drafts 13` proposes a longer passage. Three replies changed on the original 72 edits. One gained an exact match, one lost it and one remained wrong. Review the diff.
* Both settings switch to six neural proposals if the last twelve advances yielded at most 24 tokens. Omit both options to use six neural proposals throughout. Attached edits give priority to the two most recent file paths in every mode.
* The lookup route requires a greedy single request with 16,384–67,584 prompt tokens. The target verifies each proposed token. Sprint4 approximates output scores, then recomputes the top 64 with the original weights. The verifier cannot guarantee the edit is correct. `--bare-function` checks syntax and the function name only.

## Chat

```sh
python3 -SB ask9.py demo --chat --context project.txt --keep-file --gaps
```

Open another chat with another file to alternate between two. Send one request at a time. `:reset` clears history. `:reload` rereads the file and clears history if the attachment changed. Ctrl-D ends the chat. The two preferred file paths share one server and may still be evicted. The first read of each new 65K file takes about 33 seconds on the test host.

For the 36 paired edit commands use `RAKE_COOL_GAPS=1 python3 -SB try_edit.py demo --compare --drafts 13`. For the seven-token comparison, restart the worker and change `13` to `7`. The two sequences each load six files and can take several minutes. The test never runs a generated function.

When finished, release the GPU with `bash stop.sh demo`. The [source notes](SOURCES.md) describe the model and draft vocabulary.
