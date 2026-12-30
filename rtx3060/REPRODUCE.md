# Replaying the RTX 3060 runs

For the new lower-memory launcher and the two faster drafting methods, see [replaying the faster profiles](FASTER-REPLAY.md). This page records the original setup.

These are foreground commands. They expect Linux, Python 3.12, the Python development headers, GCC, G++, and a working NVIDIA driver. All measurements here ran on Rake under kernel 6.8.0-155-generic and NVIDIA 620.85.02. The exact software versions are in [hardware.txt](results/hardware.txt) and [requirements.txt](results/requirements.txt).

## On Rake

The environment and the two models used in the launchers are in `$HOME/qwen3`. Use that directory in each terminal. Start one profile at a time. The server binds to loopback and writes a random port and bearer key to a private file named after the run, e.g. `demo.local`. Keep those files private. They are excluded from the measurement archive.

For small changes to a supplied function, run `bash lean.sh "$PWD/models/q4" demo`. For generation with a learned draft model, use `bash generate.sh demo 3`. The second argument to `generate.sh` is how many tokens to draft per step. Stop the server with Ctrl-C or `bash stop.sh demo` from a second shell in the same directory.

For an interactive smoke test in a second Rake shell, use the following command in the same directory. It prints the streamed answer and end-to-end timing. It will not run the generated code.

```bash
printf '%s\n' 'Write a Python function to find the first repeated word.' | python3 -ISB ask.py demo
```

In another terminal, use a fresh output name for each run. Run the fixed-size benchmark and Python tasks separately.

```bash
bash run.sh demo example --warmups 1 --cases 256,128,1,7 2048,128,1,3
bash coding.sh demo examplecode edits new_code fresh writing
```

`coding.sh` warms the engine, then sends sequential requests through the local streaming API. Its four task sets each use six prompts. To reproduce only the two edit sets, pass `edits fresh`. Use a new server to compare configurations and collect the cache-hit counts. Never run both servers on the same GPU at once during a measurement.

## Rebuilding the environment elsewhere

Use a clean, private working directory with these scripts, a CUDA-capable GPU and a compatible driver. The Rake installation used Ubuntu's matching Python headers unpacked into `headers/usr/include` inside the test directory. A machine with the system Python development headers installed can use those directly. Python wheels include the CUDA 13.0 compiler. The launcher points FlashInfer at the wheel libraries only for this process.

```bash
umask 077
uv venv --python /usr/bin/python3.12 .venv
uv pip install --python .venv/bin/python -r results/requirements.txt
uv pip check --python .venv/bin/python
bash prepare.sh q4 models/q4
bash prepare.sh eagle models/eagle
```

`models.json` pins exact public Hugging Face revisions. The fetcher checks file hashes, skips executable repository code, and downloads only model metadata, tokenizer assets, licenses when present and safetensors weights. The two smaller models can be restaged with `bash prepare.sh smol models/smol` and `bash prepare.sh lfm models/lfm`.

## Measurement controls

The base command was `bash serve.sh base "$PWD/models/q4"`. The launcher sets the served name to `bench`, one GPU, tensor parallelism 1, seed 17, 4,096 context tokens and 78% target memory utilization. It disables prefix caching unless requested. All chat sampling used temperature zero. Hardware clocks, voltage and power limit were left at their normal settings.

- For the single-stream and concurrency baselines, use `bash run.sh base measured --warmups 1 --cases 256,128,1,7 2048,128,1,3 256,128,4,3 256,128,16,3 256,128,32,3 --chat`. Case fields give input tokens, output tokens, simultaneous requests and timed repetitions.
- For the cache test, compare the base command with `bash serve.sh cached "$PWD/models/q4" --enable-prefix-caching --enable-prompt-tokens-details`. Use `bash run.sh cached cachedrun --warmups 1 --shared 1984 --cases 2048,128,1,5`. Each request changes the remaining 64 tokens. Run with `--shared 1024` and `--shared 0` for the partial and cold tests.
- For the five-, twelve- and twenty-four-token comparisons, append `--speculative-config '{"method":"ngram","num_speculative_tokens":12,"prompt_lookup_min":3,"prompt_lookup_max":8}'` to the base command and vary the number 12. The measured latency settings are in `lean.sh` and `generate.sh`.
- For the tiny model's throughput sweep, use `bash serve.sh many "$PWD/models/smol" --performance-mode throughput --max-num-seqs 128 --max-num-batched-tokens 8192 --stream-interval 8 --disable-log-stats --disable-uvicorn-access-log`. Use `bash run.sh many sweep --warmups 1 --cases 256,128,1,7 256,128,16,3 256,128,32,5 256,128,64,3 256,128,128,3`. Its grouped stream messages change token delivery granularity.

## Reading the traces

The client opens HTTP connections before the timed barrier. The wall clock spans sending the request through receiving the stream terminator. Time to first token uses the first event reporting a positive generated token count. Decode speed excludes all tokens in that first event and times the rest through the last token-bearing event. Aggregate throughput divides the full output count by the span from the first request start to the last response end. Input tokens never enter the throughput numerator. Cold model loading, compilation, SSH and internet latency are outside these timings.

Fixed runs use reproducible random token IDs, force the requested length and ignore EOS. They isolate serving mechanics. Repetition in their outputs can flatter speculative decoding. Use the Python task traces for speed comparisons involving speculation. Edit scoring strips optional markdown fences and compares parsed syntax trees with an independently constructed target. Text equality compares the entire reply. Neither check executes generated code. The additional writing prompts have no reference solution. Syntax equality between two runs is only a consistency check.

Copy the result JSONL files and their `.scores` companions into `results/` beside the scripts to re-run the analysis. From the directory above `results/`, run the following commands with Python 3.12 or newer.

```bash
python3 -SB validate.py
python3 -SB paired.py qcontrol qlean
python3 -SB paired.py qcontrol qe3
```

`validate.py` checks token counts, monotonic chunk timestamps and reported rates, then writes `summary.csv` and `coding.csv`. `paired.py` verifies the prompt text and input counts before writing per-prompt comparisons. Measured prompts and replies are in the JSONL files. The original code excerpts for the longer edit set are fixed in `fresh.json`.

## Profile names and extended analysis

The JSONL file stem identifies the measured configuration. The `.cli` files record the launch and its optional flags on separate lines. Some earlier runs loaded the same verified model from temporary RAM storage, subsequently removed. Substitute the current model path when replaying them.

| Stem | Configuration |
|---|---|
| `smol1`, `lfm1`, `qbase` | SmolLM2, LFM2.5, and 4-bit Qwen3 with standard benchmark settings |
| `smolt` | Tiny model, higher concurrency, grouped token delivery |
| `qcache` | Base 4B model with prefix reuse enabled |
| `qcontrol` | Standard 4B server, extended coding baseline |
| `qspec`, `q12`, `q24` | Prompt-based n-gram drafts of 5, 12, or 24 tokens |
| `qfast`, `qlean` | Interactive edit profiles, GPU memory fractions 0.78 and 0.60 respectively |
| `qleanb` | SSD-backed repeat using the lower memory setting during concurrent builds |
| `qmatch` | Matched 4B control for learned drafting, four simultaneous sequences, 8,192 batched tokens and interactivity mode |
| `qe2`, `qe3`, `qe3b`, `qe5b` | Matched settings with EAGLE-3 drafting two, three, three again, or five tokens |

`qbase-new_code` and `qspec-new_code` are early trials with a 192-token limit. `qspeclong-new_code` and the later generation comparisons raise the cap to 384. The first `qe3pilot-writing` run used a 512-token cap. The additional six-prompt suite in the main comparison used 1,536 tokens. An early `qe5` test coincided with the start of CPU-intensive builds. The extended tables use the repeated `qe5b` run and record CPU load. The coding client starts after one short warm-up and two simple fixed-size requests. These warm-up requests are excluded from the coding totals.

Run these commands to regenerate the extended comparison files.

```bash
python3 -SB paired.py qmatch qleanb
python3 -SB paired.py qmatch qe3
python3 -SB paired.py qmatch qe3b
python3 -SB paired.py qmatch qe2
python3 -SB paired.py qmatch qe5b
python3 -SB draft_sweep.py
python3 -ISB load_report.py
```

For the matched control launch, use `bash serve.sh control "$PWD/models/q4" --max-num-seqs 4 --max-num-batched-tokens 8192 --performance-mode interactivity`. For the learned draft sweep, launch `bash generate.sh demo 3` and substitute two or five as needed. Prefix caching is off for this sweep. To compare the latency of entirely fresh prompts, use one fresh process per configuration and a unique output name.
