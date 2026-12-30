# Replaying the English message benchmark

The [prompt file](prompts.json) is synthetic. No private messages, remote model calls or real recipients were used. Nothing in the test sends the drafted emails or texts. Two of the ordinary chat requests include a short prior exchange. Each request is independent and has a short English prompt.

## Review the measurements

The ZIP contains the Python client, server launchers, prompts, replies, sampling settings, request timings, and telemetry. It excludes trained weights, environments, caches, private endpoint files and server logs. To check the saved results offline, run `python3 -SB analyse.py` in the extracted directory with Python 3.10 or later. This checks the inputs, counts and timing math and regenerates [summary.csv](summary.csv), [comparisons.csv](comparisons.csv), [timings.csv](timings.csv) and [load.csv](load.csv).

The main runs have a limit of 1,536 output tokens. There are six prompts in each category. Each run begins with two unrelated warm-up requests. All timed requests use an OpenAI-compatible streaming chat endpoint on loopback, one client at a time, top-p 1 and a separate fixed seed per prompt. The run suffixes 0 and 7 refer to temperatures 0 and 0.7. The former uses greedy decoding. With sampling, common seeds do not guarantee identical answers across serving strategies.

* The initial runs `fast0` and `fast7` used a 640-token limit. Both cut off one open-ended answer, so they are retained separately. The later runs test all the same prompts with a higher limit.
* The `tuned` server uses the original 4B model and its compact INT4 EAGLE-3 draft, via `quick.sh generate`. The `plain` server skips the draft via `quick.sh control`.
* The optional `head` runs use `quick.sh head8`. The extra model copy has an INT8 final projection and the same compact draft. To stage the optional copy once, run `CUDA_VISIBLE_DEVICES="" .venv/bin/python -B pack_head.py q4h8` after staging q4.
* The full-length 0.7 runs start with texts, then email, everyday chat and longer writing. The full-length 0 runs reverse the request order, apart from `plain0b`, a repeat in forward order after large host stalls. The pilot runs `fast0` and `fast7` used forward and reverse order respectively. Check the per-run `.args` files for exact commands.
* Server settings were one GPU, 60% memory target, 4,096 context tokens, up to four sequences and an 8,192-token scheduling budget. Only one request was active. [Engine diagnostics](results/engine-facts.csv) show the weight loading and engine initialisation durations. [Hardware and software details](results/hardware.txt) and the [environment snapshot](results/requirements.txt) describe the Rake setup.

## Timing

The timer starts immediately before the request is posted over an open loopback connection. The first visible content time uses the first stream event containing any non-whitespace text. The completion time ends at the stream's completion marker. The reported decode rate takes the increase in tokens between the first and last token-bearing events and divides it by elapsed seconds between those events. The headline value is the median of those per-request rates. Overall throughput divides all output tokens by summed request time, including initial waits. Approximate English words per second use whitespace-delimited words and can include formatting and emoji.

Rake was also doing other work. Telemetry covers the sampled host and GPU conditions. The client excludes startup, initial compilation, warm-up, benchmark setup and the gaps between requests. It does not measure network latency to the laptop, a large conversation history, multiple users, or an external messaging service. Prefix caching is off. There is no response-quality score.

## Collecting new data

Run in a private working directory on a Linux NVIDIA host. The archive has a software snapshot and staged-model scripts. Rake already has the models and vLLM environment in `$HOME/qwen3`. On a fresh host with a compatible driver, Python development headers, C++ compiler and uv, stage them once as follows.

```bash
umask 077
uv venv --python /usr/bin/python3.12 .venv
uv pip install --python .venv/bin/python -r results/requirements.txt
bash prepare.sh q4 models/q4
bash prepare.sh eagle models/eagle
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -IB pack_draft.py e4
```

Start a single server in the foreground using `bash quick.sh generate demo`. For the plain comparison use `bash quick.sh control demo` after the previous server has exited. Each server listens only on localhost. It creates a private `.local` file for its port and bearer key. Keep this file private. From another terminal on the same machine use fresh trace names.

```bash
bash prose.sh demo example7 --temperature 0.7 --seed 359 --limit 1536
bash prose.sh demo example0 --temperature 0 --seed 359 --limit 1536 --reverse
bash stop.sh demo
```

Move the new `.jsonl`, `-gpu.csv` and `-host.csv` files to the results directory to include them in a local analysis. The original runs used a temporary RAM directory for these files and the compilation cache. The model files stayed on the SSD.
