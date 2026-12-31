# Edit a single Python function

Focus Name adds a way to start the answer with the function name from the input. The client leaves the opening parenthesis to Qwen, which can then generate it together with the first argument. This changes the prompt. It can also change the answer. Review every suggestion.

Use the existing Qwen3.5-4B AWQ installation with vLLM 0.36.0 and Sprint4. This client is experimental. It is for one private reader on the prepared host. Extract the ZIP under `~/qwen35` in a new directory. It contains no weights. Stop any earlier model on the same GPU before starting.

In the first terminal, start the server under the sensor supervisor.

```bash
cd ~/qwen35/focus-name
python3 -SB temperatures.py --serve demo
```

In a second terminal, ask for one change to a function with an attached reference file. Use your own single, undecorated Python function on standard input. Leave off the optional `--bare-function` during inspection to see all the generated text.

```bash
cd ~/qwen35/focus-name
python3 -SB ask_name.py demo --context project.txt \
  --edit 'Change the default timeout from 15 to 30 seconds.' \
  --source-drafts --begin-function --bare-function --gaps < function.py
```

* The name is supplied once. A proposed rename, a decorator or a multi-function edit needs another workflow. The completion cap counts only tokens produced by Qwen.
* The optional filter checks syntax and the name. Wrong changes and missing comments can pass. The program prints suggestions and never runs or saves the returned code.
* Remove `--begin-function` to let Qwen start the reply freely. The ordinary `ask9.py` client is also included.
* The server can reuse tokenized text in memory between related questions. `--no-text-cache` disables that CPU optimization. Source drafting still uses the worker's ordinary verification with approximate vocabulary scoring.
* Start with an isolated test file. Nothing in this client checks that the requested change is appropriate for your project.
* Keep the first terminal open. To stop the model, run `bash stop.sh demo` from this directory in the second terminal.

See `SOURCE-EDITS.md` for further details about source drafts, the fallback and the terminal exercise. Both clients use the same 131,072-token limit for input plus output.
