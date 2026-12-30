# Reproducing the 9B speed tests

Use `python3 -SB report.py` with Python 3.10 or newer in this directory to verify the saved traces and rebuild the tables. The offline report uses only the Python standard library. The [hardware](results/hardware.txt), [packages](results/requirements.txt), [checkpoint revision](models.json), prompts and timed streams are included. Weights, credentials, private endpoints and raw server logs stay out of the archive.

## What the profiles do

All runs used the same [community AWQ checkpoint](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit), vLLM 0.36.0 and one 12 GiB RTX 3060 on Rake. The server has a 4,096-token context, text only, thinking off, prefix caching off and stock GPU clocks. Only one streaming generation request ran at a time. There are no cloud calls during inference.

The [shared loader](shared_mtp.py) avoids creating two temporary vocabulary matrices at startup. It verifies that the draft uses the target's embedding and output modules by identity. It depends on vLLM internals and checks the version, model and parallelism assumptions. The package installation and checkpoint files stay unchanged. The plugin lives in a private directory on the server process's import path.

The [draft projection](fast_draft.py) replaces the proposal model's scoring function. A full output projection reads 248,320 rows of 4,096 two-byte elements each. Scoring just the first 32,768 rows plus the last 288 cuts that weight read from 1.89 GiB to about 258 MiB. Keeping the tail includes the chat stop tokens. The remaining scores are filled with a large negative number. The resulting tensor still has all 248,320 columns. vLLM samples from the same draft scores it uses during verification. The target checks all vocabulary entries. The choice of common, low-numbered token IDs favours English. A target token outside the shortlist can still be returned when a proposal fails.

The following options appear in the saved `.cli` files.

* `quick.sh 9b plain` uses the base checkpoint. `shared1` and `shared2` add one or two greedy MTP proposals with the full draft vocabulary.
* In `fast9.sh 9b p4s96`, the letter p selects [probabilistic draft sampling](https://docs.vllm.ai/en/stable/api/vllm/config/speculative/), 4 is the proposal count and 96 selects the first 96 × 1,024 rows plus the tail. The suffix `s0` keeps the original full projection. The number of tokens actually accepted varies with the request.
* `RAKE_DRAFT_BITS=4` packs a separate 4-bit copy of the chosen draft rows in groups of 32. [The Marlin conversion](draft_marlin.py) checks its result on three random vectors against direct multiplication with dequantized weights and also reports the error relative to the original. At 98,304 rows the packed data and scales occupy 216 MiB. Only proposals use this copy.
* `RAKE_RESCORE=128` selects 128 candidates from the packed draft and recomputes their scores at original precision. `RAKE_VERIFY=block` selects vLLM's implementation of [block verification](https://arxiv.org/abs/2403.10444). Runs without this setting use standard rejection sampling. No run forces acceptance.
* `RAKE_HEAD_BITS` is a separate experiment that also quantizes the main model's untied output projection in GPU memory. It can change the target distribution. Leave it unset to preserve the checkpoint's original target precision.
* `RAKE_GPU_FRACTION` sets the vLLM planning budget. The tables give measured device memory. [An earlier four-proposal launch](results/failed-four-087.txt) failed its cache budget at 0.87. Increasing it to 0.90 kept the same context length.

## Measurement

Each main trial warms up twice, then sends the same [24 prompts](prompts.json) in order. Temperature is 0.7, top-p is 1, seeds are 359 through 382 and the limit is 1,536 generated tokens. The [12 additional prompts](holdout.py) use separate seeds. [Six greedy texts](greedy.py) repeat the first six main prompts at temperature zero. [Eight exact copy prompts](outside.py) include several languages, punctuation, emoji and code. Their token IDs come from re-tokenizing the returned text. These checks cover only a small selection of answers.

The client uses an open loopback connection. Startup, connection setup, metric reads, remote network transit and rendering are excluded. The prefill measurement is the change in the vLLM prefill counter for one request. The client checks that the engine processed every input token. First visible text ends at the first non-whitespace content. Elapsed time ends at the final stream marker. The streaming rate divides tokens delivered after the first event by the time from that event to the last token event. Median speed gives each prompt equal weight. Pooled speed adds the token counts and the intervals before dividing. Both describe a single active request. Replies can vary in length and content even with matching seeds.

The length sweep uses 64 through 4,000 input tokens including the chat template. It warms each length once, rotates the order over three recorded rounds and allows eight output tokens. Full-device memory was sampled every 100 ms from launch through shutdown and every 500 ms during the message and length tests. Startup is the interval up to the start of the message sampler. Shorter spikes can be missed. The driver's free memory excludes its reserved region. Temperature, thermal limiting and host load vary. The samples in `results/` include those conditions.

In the third 256-token trial of the fast repeat, all eight output tokens arrived in one event. The original progress printer failed after saving all 24 rows because it tried to include a missing decode rate in a median. The updated printer skips undefined rates. The saved prefill, memory readings and other observations remain usable. None of the main 24-message trials depend on this missing value.

## Running on Linux

Use Python 3.12 with development headers, a C++ compiler, uv and a compatible NVIDIA driver. From a new directory containing the extracted scripts, prepare the pinned checkpoint once.

```bash
umask 077
uv venv --python /usr/bin/python3.12 .venv
uv pip install --python .venv/bin/python -r results/requirements.txt
bash prepare.sh q35-9b models/q35-9b
```

Use a fresh run name. Start one server in the foreground. The recording wrapper writes the server log to the named file.

```bash
RAKE_DRAFT_BITS=4 RAKE_GPU_FRACTION=0.90 bash capture.sh fast9.sh 9b p4s96 qzexample
```

Once `qzexample.pid` exists, open another terminal in the same directory. The measurement script waits for readiness. Use only one client at a time.

```bash
bash measure.sh qzexample qzexample --mode chat --rounds 3
python3 -SB greedy.py qzexample
python3 -SB outside.py qzexample
python3 -SB holdout.py qzexample
bash measure.sh qzexample qzexamplelengths --mode lengths --rounds 3
bash stop.sh qzexample
```

The reproduction uses the same settings and an equivalent local launcher. Some early runs preceded the optional precision and verification flags. The reference recorded its copy checks after the length sweep. The recorded `.args` and `.cli` files document which phases ran for each server. The offline report reads the archived evidence in `results/`. New recordings remain in the working directory so they cannot silently replace the archived comparison.
