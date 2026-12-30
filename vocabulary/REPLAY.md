# Replaying the vocabulary experiment

## Laptop replay

Run from the repository root with Python 3.11 or newer and Bash. These steps use only the standard library. They read local response traces and the public ID lists. No CUDA environment or checkpoint is involved.

```sh
python3 -SB vocabulary/screen.py
python3 -SB vocabulary/generalize.py
python3 -SB vocabulary/boundaries.py
python3 -SB vocabulary/analyse.py
python3 -SB vocabulary/proof.py
python3 -SB vocabulary/cohorts.py
python3 -SB vocabulary/device.py
(cd vocabulary && python3 -SB -m unittest test_study)
```

[screen.py](screen.py) first checks the IDs against input and reply hashes for every prompt. It rebuilds [coverage.csv](coverage.csv) from [inputs.jsonl](inputs.jsonl). The fit partition contains 48 early responses, comprising 24 story and code prefixes, 12 greedy fiction replies and 12 short edits. The 107 evaluation prompts are disjoint. The 60 new replies in [fresh_tokens.jsonl](fresh_tokens.jsonl) are joined by [generalize.py](generalize.py) to the first four-draft results in [installed](data/installed/). They provide [holdout.csv](holdout.csv). A row named `all` is a pooled token total and includes incomplete replies. In the original screen the `code` and `everyday` rows also pool subgroups, so summing all CSV rows double-counts prompts.

Only the optional reconstruction of token IDs requires an external dependency. In a separate environment use `tokenizers==1.0.1` with [the tokenizer JSON at the measured revision](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit/blob/d3e78b50c727b1f34802f440ca84b25781625352/tokenizer.json). Both scripts check its SHA-256 digest. Set `TOKENIZER` to the path of that metadata file. No weight file is required.

```sh
python3 -B vocabulary/screen.py --retokenize "$TOKENIZER"
python3 -B vocabulary/generalize.py --retokenize "$TOKENIZER"
python3 -B vocabulary/proof.py --tokenizer "$TOKENIZER"
python3 -B explorer/labels.py --tokenizer "$TOKENIZER"
python3 -B rtx3060/qwen35/coverage/compare.py "$TOKENIZER" vocabulary/vendor/draft_vocab_ids.json
```

The 24 new edit prompts embed complete functions and each exact text change. Only the prompt field goes to the model. The evaluator checks each specified replacement occurs once and parses both reference functions offline. Responses are compared as strings and are never executed. The [paired analysis](analyse.py) pools token counts over elapsed time before computing relative changes. For each confidence interval it resamples paired prompts with replacement, keeping repeated observations together.

The in-process engine records the original generated IDs. For the input side, [proof.py](proof.py) reconstructs the single-turn, text-only template with thinking disabled. It checks [rendered.jsonl](rendered.jsonl) against message hashes and the observed prompt lengths. It separately checks the number of replaced rows, the first token, the length of each subsequent block, the count of verification rounds and the position of every output ID outside the draft vocabulary. The first token comes from prefill. The final block may end at a stop token or a length limit.

The explorer checks that joining the [observed pieces](../explorer/pieces.json) reproduces all text from the two fresh code groups. These 2,286 labels are decoded from the recorded IDs with the [pinned tokenizer](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit/tree/d3e78b50c727b1f34802f440ca84b25781625352), released under [Apache 2.0](vendor/LICENSE). The table contains only the labels appearing in those replies. An empty label denotes a special token. Decoding one piece at a time need not preserve arbitrary Unicode. The explorer checks the exact concatenation for every displayed sequence.

## Live HTTP controls

These require an already prepared Linux vLLM 0.36.0 environment and an idle [Stride installation](../rtx3060/qwen35/stride/CHAT.md) in its own systemd user scope. Set `REPO` to this repository's absolute path on that host. Run as the unprivileged account that owns the server, from a separate terminal. Example server name `demo`. The benchmark checks that the service is idle and on loopback. It reads the key locally. It stores no endpoint files in the results.

```bash
set -e
umask 077
work=$(mktemp -d)
cp "$REPO"/vocabulary/{probe.py,engine.py,fresh.json} "$work/"
cp "$REPO"/rtx3060/qwen35/warm/{track,prefill,sample,messages,trial}.py "$work/"
python3 -SB "$work/probe.py" "$HOME/qwen35/stride" demo
```

Use a new directory for the reversed pass and add `--groups new-edits --reverse`. The second pass changes both the pair order and the priming sequence. Use within-pass contrasts. The three initial priming requests are separate from the 84 measured requests. The repeat contains five priming and 48 measured requests. The client measures end to end from the connected local POST through the end marker, including queuing, rendering, prefill, decoding, streaming and finalization. The streaming numerator excludes every token in the first event. The denominator runs from the first event containing a token through the last such event. First visible text and the first token event can differ.

## Live in-process engine

[stage.py](stage.py) creates a private copy of the pinned plugin. Its [bank](bank.py) allocates buffers before capture. Between requests it copies the selected packed Marlin tensors into those addresses. With input adaptation it re-packs at most 256 rows, including the scales, and updates the vocabulary mapping. The builder requires byte-exact agreement with the corresponding static rows on startup. It changes only the proposal projection. The 4-bit, full-width Sprint target and its 64 original-weight corrections are unchanged. No relaxed verifier is registered.

[engine.py](engine.py) assumes one in-process engine and a single active request. It refuses a nonempty engine. Its global proposal bank is unsuitable for concurrent requests or a general HTTP server. Timings start before rendering and include proposal preparation, engine submission and detokenization. These runs omit the HTTP server and have a smaller cache and context limit. Compare arms within the same process.

Stage on the laptop. The generated directory contains code, text prompts, metadata, ID lists, credits and a checksum manifest. Supply the existing checkpoint only on the GPU host.

```sh
python3 -SB vocabulary/stage.py /path/to/fresh-directory
```

Review [scope.sh](scope.sh) before use. The original machine has a single NVIDIA GPU, cgroup v2, a CUDA-enabled vLLM environment, a working directory on executable tmpfs and a disk at `/dev/sda`. The script uses a transient systemd scope, drops privileges before launching Python, disables swap for that scope and caps CPU, I/O and memory. It makes no permanent system configuration changes. The 448 MiB KV cache and 39% PyTorch allocator cap are specific to this experiment. On the host, from inside the copy, with `BASE` pointing to the existing directory containing `.venv`, `models/q35-4b`, `engine-cache` and `headers`, run the following command.

```sh
bash scope.sh "$BASE" --groups edits,last,functions,stories,chat,checks,new-edits,new-code,new-chat
```

The run is deliberately bounded. It exits when the requests finish. For the initial 40,960-row run, disk priority started at idle and moved to best effort level 7 when the import stalled. The launcher now starts at level 7 and uses the canonical virtual environment path to allow reuse of Python bytecode. Both configurations retain the separate throughput caps. There is no checkpoint transfer to the laptop. Transfer only `experiment.json`, `result.jsonl`, `prime.jsonl` and `samples.gpu` to a fresh subdirectory of `vocabulary/data/`. Keep the raw engine log, caches and model links on the GPU host.

The first launcher used Bash integer arithmetic on a fractional temperature. The temperature check failed open at 52.06 °C, below the intended start limit of 62 °C. The current gate accepts fractional readings and rejects missing data, hot or busy devices and multiple GPUs. The separate temperature monitor operated during the first run. The first run also raised its own OOM score adjustment to 750 while the host was busy. Subsequent runs do so at startup to make the disposable experiment a preferred candidate for reclamation. The loader leaves the existing server alone.

The [longer window study](LENGTHS.md) uses the distinct `--arms` syntax with an explicit proposal length. It captures shapes for multiple request counts to expose all requested lengths through vLLM's scheduler. The harness submits one request at a time. The physical number of live requests stays at one regardless of the configured maximum. Later runs hash the actual rendered input IDs as well as the plain message.

Two launches were stopped while loading the model on the shared machine. The first overlapped five build workers. The second overlapped four workers and rising swap use. Neither reached warmup or submitted a measured prompt. Compare [the records of the staged code](../provenance/README.md#reconstructing-the-experiments) when repeating the study.

In the successful combined run we paused the loader for about 44 seconds while the host was under memory pressure. The engine startup timer includes that pause. Startup took 959.7 seconds and the eight warmups took another 9.1 seconds. No measured request overlapped the pause. The existing server stayed resident, with a separate GPU allocation. Half-second card readings include both processes. The change in allocated memory is an estimate for the additional process.

All three phases reached their completion messages. Host memory pressure rose during teardown and the worker remained blocked on disk for over a minute after writing the last sample. We sent SIGTERM to the completed worker to release its memory. The shell returned 143. The archive contains all 576 length trials, 768 copy trials, 336 temperature trials, 16 warmups and five terminal checks. The GPU monitor stopped about 100 seconds after the final request. The [temperature study](../sampling/README.md) reports a separate gap in device readings during two requests.

Use `--rows N` at staging time to prepare a separately ranked, smaller draft projection. A width smaller than 40,960 uses the mixed list. The default run compares input adaptation with its static control at that same width. Different process launches can have different background loads. Always report completion length, answer equality, paired ordering and latency together.
