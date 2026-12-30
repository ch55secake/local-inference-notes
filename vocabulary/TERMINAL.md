# Single-stream prompt experiment

Use this optional foreground client to try the draft vocabulary experiment. It runs a private, in-process vLLM engine, so it needs exclusive access to a free GPU. It does not attach to the installed HTTP endpoint. No server is stopped or reconfigured. This is experimental code for the specific Qwen3.5-4B AWQ installation on Linux with vLLM 0.36.0, not a general-purpose model loader.

## Run

Extract the ZIP beside your existing `models`, `.venv`, `headers` and `engine-cache` directories. Enter the extracted `prompt-english` or `prompt-output` folder. If you store these separately, set `QWEN_HOME` to the parent of those four directories. The model directory must be named `models/q35-4b`. The measured runtime includes Python 3.12 and CUDA 13 packages in `.venv`. Use an unprivileged shell on the GPU host. The launcher checks for another compute process, available memory and GPU temperature before it loads anything.

```bash
bash console.sh --interactive
```

Wait for **Ready** before measuring a request. Loading the engine and exercising the three proposal lengths can take minutes. Keep this process open while using it. The client never writes generated code into a file. Review every suggestion.

```text
Give a one-paragraph explanation of a cold front.
:code Write a Python function that returns unique words in input order.
:edit Change the default to 12.
def size(n=8):
    return n
:end
:quit
```

Type `:cancel` to discard an edit before submission. Each request is independent. Stop with `:quit` or Ctrl-D. Use a pipeline for a single request only when you are prepared to pay for engine startup again.

```bash
printf '%s\n' 'def size(n=8):' '    return n' | bash console.sh --edit 'Change the default to 12.' --drafts 6
```

## Copy a likely continuation for edits

To try the [copy experiment](../lookup/README.md) in the English terminal, start a fresh session with the following command. Each `:edit` will propose continuations of up to eight tokens using vLLM's GPU n-gram lookup. The normal Sprint target checks each proposal greedily. Chat and `:code` still use four neural proposals. The extra kernel compilation can add time to startup.

```bash
bash console.sh --interactive --copy native
```

Use `--copy weighted` to try the other GPU rule. It looks for a position in the prompt using up to 12 recent output tokens. Both settings require `--drafts 8`, the default. Leave out `--copy` for the neural draft with prompt adaptation. If you use a one-shot invocation, specify `--edit` and the instruction. No source is overwritten.

The 24 new comparisons used the English terminal's proposal list, selector and kernels inside the timing harness. The command-line option was added afterwards and tested with a simulated console. The timing loops exclude shell startup. The Output terminal can also use these kernels but was not timed in this configuration.

## Interpretation

The [five live checks](data/lengths/terminal.json) exercised the English list after the [length experiment](LENGTHS.md). At both six and eight proposals the client changed the default to 12, inserted two prompt IDs and produced identical code. Switching back to chat yielded the same one-word answer as before the edits. One code request waited 779 ms before returning an assignment in Markdown backticks. This is a check of routing and streaming. It does not establish that this model always returns runnable code. These checks used the loaded engine directly. The ZIP and shell wrapper have separate offline tests.

* `list.txt` identifies the static draft list. Only edits adapt the last 256 ordinary rows to the prompt. Chat is sampled at temperature 0.7. Code and edits are greedy. Chat and code use four proposals. Edit proposals can be set with `--drafts 4`, `--drafts 6` or `--drafts 8`. The initial experimental choice is eight.
* The engine enables normal block verification and uses the approximate Sprint projection. It can return incorrect statements, invalid code or an incomplete answer. There is no relaxed mode. The 1,536-token context includes the input and template. Responses are capped at 1,024 tokens by default and may be shortened to fit. Use `--max-tokens` to adjust the requested cap.
* Output goes to stdout. Diagnostics and timings go to stderr. The first-text timer includes request preparation and writing the first visible fragment. The per-request rate includes the wait. Gaps are measured at the engine. The launcher creates temporary configuration files, reuses the existing compilation cache and keeps model weights on the GPU during decoding. It saves no conversation or request trace.
* The mutable list depends on strictly serial execution. Do not place this client behind a concurrent API. The supplied files contain no model weights, endpoint files or environment.

The project credits ch55secake as author and Codex for research assistance. The English index derives from wordfreq under CC BY-SA 4.0. The Output index uses HyperQwen IDs with 16 substitutions from the English ranking. See `SOURCES.md`, `HyperQwen-README.md` and `HyperQwen-LICENSE` for attribution.
