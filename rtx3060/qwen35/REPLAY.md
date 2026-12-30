# Replaying the Qwen comparison

The host is Rake, a Linux machine with a 12 GiB GeForce RTX 3060. The comparison uses vLLM 0.36.0, a single local streaming client, a 4,096-token context and disabled prefix caching. See the [hardware](results/hardware.txt) and [software](results/requirements.txt) records.

## Weights

The two post-trained models are [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B). The [4B](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit) and [9B](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit) downloads are community AWQ conversions with group size 32 and selected layers kept at higher precision. The exact Hub revisions are pinned in [models.json](models.json). The downloader checks every staged file against its Hub hash. It excludes remote Python code. The test runs with local weights and telemetry disabled.

The [vLLM recipe](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html) describes the text-only flag, non-thinking requests and multi-token prediction (MTP). MTP uses the newer checkpoint’s own draft weights. The Qwen3 baseline used a separate EAGLE-3 model.

## Check the saved data

Run `python3 -SB analyse.py` with Python 3.10 or newer. The script checks timing order, output counts, prompt order, and prefill metrics when present. It recalculates per-request decode rates for traces with stream timestamps. It rewrites [the summary](summary.csv), [message groups](groups.csv), [per-request timings](timings.csv) and [prefill by input length](lengths.csv).

Open [compare.html](compare.html) directly to read the model outputs. All data and code are embedded. Use the menu or arrow keys to move between questions. Select a profile inside the Qwen3 or Qwen3.5-9B card to compare replies with and without prediction. Run `python3 -SB review.py` to regenerate the viewer from [viewer.json](viewer.json).

Run `python3 -SB greedy.py results/q9base.greedy results/q9share.greedy` to compare the six zero-temperature text replies. To record a new set from a running server called `demo`, use `python3 -SB greedy.py demo` from the same directory. This creates `demo.greedy` and requires an unused filename. The six prompts overlap the 24-message workload and supply a check on exact text under different decoding paths.

The original Qwen3-4B-Instruct-2507 runs were made on the same machine in an earlier session. The file `q3original.jsonl` contains the original client timestamps. The separate `q3plain.jsonl` and `q3tuned.jsonl` replays recorded vLLM counters. In these replays, the previously computed decode rates were saved without individual stream timestamps. The new Qwen3.5 recordings include both counters and timestamps. The models ran at different times and other CPU and storage work varied. Small latency differences are hard to attribute to the choice of model. During the first 4B sample, separate CPU token-count queries were used to prepare the length sweep. Only one generation request ran at a time.

## Run new requests

On Rake the server files are in `$HOME/qwen35`. The archive omits trained weights, virtual environments, build caches, private keys and raw server logs. For a fresh Linux setup, use a compatible NVIDIA driver, Python 3.12 with development headers, a C++ compiler and uv. Prepare the chosen weights once.

```bash
umask 077
uv venv --python /usr/bin/python3.12 .venv
uv pip install --python .venv/bin/python -r results/requirements.txt
bash prepare.sh q35-4b models/q35-4b
bash prepare.sh q35-9b models/q35-9b
```

Each server listens only on loopback. Start one profile in the foreground from the benchmark directory. The corresponding `.cli` file in `results/` gives the exact command used for each saved run. The name in the last argument identifies the server. The following example uses a fresh name.

```bash
bash quick.sh 4b plain demo
```

From another terminal on the same host in that directory, run the following commands. The measurement script waits for server readiness. Use new filenames for each measurement so that earlier data stays intact.

```bash
bash measure.sh demo example --mode chat
bash measure.sh demo examplelengths --mode lengths --rounds 3
printf '%s\n' 'Write a thank-you for covering my shift.' | python3 -SB ask.py demo
bash stop.sh demo
```

## Reading the results

* Each run starts with two warm-up messages. The 24 [synthetic English prompts](prompts.json) cover short texts, work emails, chat and guided writing. They use temperature 0.7, top-p 1, the same per-prompt seeds and up to 1,536 generated tokens. Requests use explicit non-thinking mode for Qwen3.5. No requests overlap. Nothing is sent to a recipient.
* The [vLLM prefill metric](https://docs.vllm.ai/en/latest/design/metrics/#engine-core-events) covers scheduling through generation of the first token. The client reads the counters before and after each request. It verifies that one request completed and the engine computed the entire prompt. First visible text measures from posting the request on an open loopback connection to the first non-whitespace content. Full reply time ends at the final stream marker. Timings exclude model startup, metric reads, network transit to the laptop and rendering.
* Decode speed uses the increase in output tokens divided by elapsed time from the first token event to the last. Each profile reports the median of its per-request rates. The overall output rate includes the initial waits. Words per second divides the total whitespace-delimited words by summed request time, which helps when tokenizers differ. Responses may change with generation settings, model, or numerical differences. Equal seeds do not ensure equal text.
* The synthetic length sweep requests eight output tokens so it can measure prompt processing close to the context limit. It verifies exact input lengths including chat formatting, warms each length once and rotates the order. The Qwen3 reference has eight trials per length. The sample counts in the length table show the repeats used for each new run.
* Device memory is sampled every half second during requests. It includes vLLM’s preallocated cache and any other GPU use. The engine’s weight allocation is listed separately in the per-server engine CSV files.

## Why the 9B predictor needed a different loader

In vLLM 0.36.0 the [Qwen3.5 predictor constructor](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/models/qwen3_5/nvidia/mtp.py) allocates a vocabulary embedding and an output layer. The [draft loading code](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/spec_decode/eagle/utils.py) subsequently shares the target modules. With this 9B checkpoint, each of the two matrices is 248,320 by 4,096 with two bytes per element. Their temporary storage would total 4,068,474,880 bytes. The [unmodified 9B MTP launch](results/stock-9b-mtp.txt) failed while allocating the second matrix. The 2,034,237,440-byte request exceeded free memory by roughly 63 MiB.

The [optional loader](shared_mtp.py) registers a plugin for one server process tree. During draft construction, it leaves two empty slots and skips reloading the vocabulary tensors. vLLM then installs the target modules in the normal sharing step. The loader checks both Python object identities, confirms that no placeholders remain, and aborts if the expected configuration is absent. The [startup record](results/q9share-load.txt) includes the verification message and hashes of the relevant files. The 3.79 GiB figure describes the size of the two avoided temporary tensors. It does not represent a measured change in steady-state VRAM use. Model weights and site-packages stay unchanged.

The shared profile depends on the internal implementation in vLLM 0.36.0, the pinned 9B weights, text-only serving, a single GPU and no LoRA. The plain 9B profile does not load the plugin. The evidence here is specific to this host and these files.
