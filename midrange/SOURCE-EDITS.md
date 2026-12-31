**Focus Edit** is an experimental BF16 client for small changes to existing Python functions. Extract `focus-edit.zip` beside the other clients in the existing `~/qwen35` installation. It includes the worker, example code and prompts. The launch instructions below apply to this version. With `RAKE_YIELD_TO_BUILD=1` the supervisor also checks for a GitHub Actions worker and stops its own server if one appears. This requires `pgrep`.

With the server ready, try the bundled example in a second terminal. The first request reads the reference file, which can take tens of seconds.

```bash
cd ~/qwen35/focus-edit
python3 -SB try_edit.py demo --size 32768
```

For your own file, send a single function on standard input and give a separate reference file. Check the returned change before using it.

```bash
python3 -SB ask9.py demo --context project.txt --edit 'Raise the default timeout to 45 seconds.' --source-drafts --bare-function --gaps < function.py
```

* `--source-drafts` asks the worker to look for likely continuations in this request. It works with `--edit`, a context file and temperature zero. The target checks each proposal using the normal Sprint scorer. The scorer itself is approximate. The feature can still produce a wrong edit.
* The worker uses this path for one eligible request at a time with 16,384 to 67,584 input tokens, including the chat template. Ordinary neural drafting remains available outside that range. The reported time starts when the client submits the request.
* The default with the flag is seven source proposals. After 12 rounds that together advanced at most 24 tokens, the scheduler changes to six neural proposals for the rest of the answer. For the fixed six-proposal experiment use `--source-drafts --drafts 6`. New code with little source overlap can take much longer on that path.
* Omit `--source-drafts` for ordinary neural drafting. The optional `--cache-group` separates prefix reuse between trials. Use the same group for questions that should share a cache. Groups are a benchmarking convenience and do not provide access control.
* For the full paired exercise, use a fresh server and run `RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1 python3 -SB try_edit.py demo --compare`. It reads each archive twice and can take several minutes. It uses temporary inputs and compares the replies without running generated code.
