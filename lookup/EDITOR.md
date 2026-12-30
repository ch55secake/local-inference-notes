# A terminal for returning edited functions

This experimental client runs one local Qwen3.5-4B AWQ engine on a prepared Linux GPU host. The model scores the vocabulary using the checkpoint’s original tied 16-bit output matrix. Its body is quantized. Every copied token must agree with the target's greedy choice. A wrong change is still possible. The terminal prints the proposed function to stdout and never writes to your source file.

## Before starting

Extract `prompt-editor.zip` into a new directory beside `.venv`, `headers`, `models` and `engine-cache` on the host. Alternatively set `QWEN_HOME` to their parent. Check that `models/q35-4b` contains the prepared checkpoint. This program uses the pinned vLLM 0.36.0 GPU runner, Python 3.12 and CUDA 13 environment from the experiments. See `rtx3060/qwen35/warm/REPLAY.md` in the source archive for the runtime. The ZIP contains code only.

Start from the extracted `prompt-editor` directory as a regular user. The foreground launcher checks for one idle, unoccupied GPU. Use it when the GPU is free. It leaves an existing service alone and never connects to its API.

```sh
bash console.sh --interactive
```

Wait for **Ready**. Enter the requested change on a single line, paste one complete function and finish with `:end` on its own line. For example, enter these four lines.

```text
Change the default from 8 to 12.
def size(n=8):
    return n
:end
```

Use `:cancel` while entering a function to discard it, or `:quit` to exit. Every edit is independent. Loading and warmup can take minutes. For a single request you can also pipe input.

```sh
printf '%s\n' 'func size() int {' '    return 8' '}' |
  bash console.sh --language Go --edit 'Return 12 instead of 8.'
```

## Options and limits

* `--language Python` is the default. You can also use `Go` or `JavaScript`. This changes the instruction, with no code parser or interpreter involved.
* The exported console defaults to `--copy weighted --drafts 15`. Weighted lookup uses up to 12 verified tokens to find a position in the prompt. `--copy native` uses vLLM's GPU n-gram proposer. Both work with `--drafts 15` or `--drafts 19`. The file `width.txt` records the maximum graph size of 19.
* The GPU trial exercised both lengths and both policies in the measurement loop. The separate streaming callback test used 19. The exporter adds the length option and selects 15 by default. The offline tests exercise both lengths with a stand-in engine.
* The 1,600-token context includes the template, function, instruction, output and space for one verification block. `--max-tokens` defaults to 768. If less space is available, the terminal reduces the output limit. An incomplete one-shot reply exits with status 3. Treat any partial stdout as incomplete.
* The client includes no draft model, HTTP service, plugin installation, source files or conversations. It reuses the existing compilation cache. Its timing starts when you submit a function and includes prompt preparation. One-shot shell launch and engine startup are separate.
* Review the proposed function against the original. Identifiers, extra fences, tabs and blank lines can change. Never pipe generated output straight into a source file.

Author ch55secake. Codex assisted with experiments, software and writing.
