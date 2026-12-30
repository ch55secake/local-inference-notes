# Replay the Qwen3.5 comparison

## Check the measurements offline

From this directory use Python 3.10 or later and Bash. The HTML page contains the prompts and responses. It runs locally without an inference server.

```bash
python3 -SB test_profiles.py
python3 -SB review.py
python3 -SB greedy.py results/bref.greedy results/qs9a.greedy
python3 -SB pilots/overlap.py results/bprobe.overlap
```

The [reviewer](review.py) recalculates the six CSV files and [reply viewer](compare.html). It checks prompt and seed pairing, token counts, stream timings, task targets, repeatability of mode changes and the correspondence between the command-line client and the measurement client. With the archive unpacked, run `shasum -a 256 -c SHA256SUMS` to check the original files and regenerated outputs. The checks require Python assertions.

## Interpret the tables

Each measurement streams one request locally. No two generations overlap. The GPU ran at its existing settings. The [hardware record](results/hardware.txt) and [package versions](results/requirements.txt) describe the Ubuntu host. The 4-bit AWQ models are [Qwen3.5-9B](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit) and [Qwen3.5-4B](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit). See the [revision pins](models.json). The runs used a 4,096-token context, disabled prefix caching and thinking, and a single RTX 3060. The output head scores the full vocabulary at 8 bits. Precision and decoding changes can affect the output.

* [Per-request timings](timings.csv) start at the connected loopback HTTP request and finish at the stream end marker. They exclude application startup, SSH, terminal rendering and the counter queries. First text means the first non-whitespace content. Gaps measure successive nonempty text events from then on. Token count events and visible text events can differ.
* [Summary](summary.csv) uses the sum of generated tokens divided by the sum of elapsed times. The streaming column excludes the first token event and the final protocol overhead. Comparisons use the corresponding Steady repeat. The fastest stream can give a longer answer. The fixed set deliberately hits a length cap. Its six prefixes are incomplete.
* The last five columns use isolated vLLM counters. The final draft can contain tokens beyond the stop or length cap. Tokens per step divides the number actually delivered after the first token event by the number of drafting steps. Milliseconds per step uses the span between first and last token events. Both are estimates. The first Steady essay run had no draft counters.
* [Client timings](client.csv) come directly from the installed client. The first request on each new server was the normal cheese prompt. The other three were chocolate, cheese with `--quick` and chocolate with `--quick`. Timing differences from [the essay suite](timings.csv) include warmup and run-to-run variation.
* [Checks](checks.csv) scores 30 short prompts at each listed temperature with seeds 44201 through 44230. The tests require exact trimmed text or a parsed JSON object and a natural stop. The 30 prompts cover eight copies, four uppercase conversions, four sorts, four reversals, six arithmetic questions and four JSON objects. They give little information about writing quality.
* [Prefill](prefill.csv) measures vLLM's prefill counter for one request. Each length includes the chat template. Every length had one warmup then two measured trials in rotated order, with up to eight output tokens. The first-text column includes prefill. The script checks the change in both prompt and computed-token counters.
* [Startup](startup.csv) measures process birth through the first observed ready log. The monitor samples about twice per second. VRAM figures cover the whole GPU. Essay VRAM uses samples within normal essay requests. The maximum includes startup and other workloads such as long prompts. Temperature and thermal slowdown refer to the entire run. The host memory and swap counters come from the server's temporary systemd scope. Disk traffic, idle time, temperature and compiler caches varied.

## Run the final profiles

On Rake, sign in and keep the existing installation in `~/qwen35`. Follow the [client instructions](installed/README.txt) for everyday use. For a fresh, separate Linux reproduction, start from a clean copy of this archive. The example assumes systemd user scopes, a compatible NVIDIA driver, Python 3.12 with development headers, a C++ compiler and uv. The installation directory needs space for weights, packages and compiler caches. Only prepare the models you want to test. The machine used for the measurements already had the weights and environment.

```bash
umask 077
mkdir -p installed/{work,config,engine-cache}
uv venv --python /usr/bin/python3.12 installed/.venv
uv pip install --python installed/.venv/bin/python -r results/requirements.txt
bash prepare.sh q35-9b installed/models/q35-9b
bash prepare.sh q35-4b installed/models/q35-4b
```

The loader and optional verifier use vLLM 0.36.0 internals and check the version. The launcher exposes the plugin only inside this server process tree. Keep the `swift/*.dist-info` directory with the code. The environment, downloaded weights, raw logs, caches, access keys and live endpoint files are excluded from the archive.

For a new trial, choose unused names. In a first Bash terminal, from the directory with this document, run the following. On Rake substitute `server="$HOME/qwen35"` in both terminals. Use `swift4` for 4B or `steady` for the reference.

```bash
umask 077
server="$PWD/installed"
bash "$server/chat9.sh" repeat9 swift >repeat9.log 2>&1
```

In a second Bash terminal, from the same directory, run these commands once the PID file exists. The two symlinks keep the private session files under the installed launcher. Run in a private directory. Stop the server from its installation directory.

```bash
umask 077
server="$PWD/installed"
ln -s "$server/repeat9.pid" repeat9.pid
ln -s "$server/repeat9.local" repeat9.local
python3 -SB startup.py repeat9
python3 -SB "$server/status9.py" repeat9 --memory
python3 -SB cli_check.py repeat9 --home "$server"
python3 -SB verify_modes.py repeat9
python3 -SB sample.py repeat9 fixed repeat9fix
python3 -SB sample.py repeat9 chsmbj repeat9ess
python3 -SB sample.py repeat9 chsmbj repeat9extra --quick
python3 -SB tasks.py repeat9 repeat9aux
python3 -SB tasks.py repeat9 repeat9grid --quick
python3 -SB sample.py repeat9 unseen repeat9trace --quick
python3 -SB sample.py repeat9 unseen repeat9joint
python3 -SB sample.py repeat9 fresh repeat9fresh
python3 -SB sample.py repeat9 fresh repeat9wide --quick
python3 -SB greedy.py repeat9
python3 -SB outside.py repeat9
python3 -SB prefill.py repeat9 repeat9long.jsonl --mode lengths --rounds 2
bash "$server/stop.sh" repeat9
unlink repeat9.local
unlink repeat9.pid
```

For Steady, omit `cli_check.py`, `verify_modes.py` and all commands using `--quick`. The measurement scripts write fresh output into the current directory. `review.py` reads the archive under `results/`. Keep new runs separate. For a GPU trace like the archived ones, start the following command just before launch in a separate shell and interrupt it after shutdown.

```bash
nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,memory.used,temperature.gpu,clocks.sm,clocks_event_reasons.sw_thermal_slowdown --format=csv,noheader,nounits --loop-ms=500 >repeat9.power
```

## Map the records

The final comparison uses `bret` for Steady, `qs9a` for Swift 9B and `qs4a` for Swift 4B. Both Swift servers ran the installed launcher. Steady used the same prior settings in a private test directory. The checksum archive includes the launcher code, the client scripts and the raw observations. Small help-text edits followed the runs. The replay client also accepts an explicit installation path.

| Suffix | Contents |
|---|---|
| `ess`, `extra` | Six full essays with seed 359, normal then quick |
| `joint`, `trace` | [18 fresh prompts](heldout.json), normal and quick, seed 92910 plus index |
| `fresh`, `wide` | 12 exploratory mixed prompts, normal and quick, seed 11340 plus index |
| `fix` | Four explanations and two coding prompts, greedy, 256 tokens each |
| `aux`, `grid` | Short correctness checks, normal and quick |
| `long` | Prompt-length sweep |
| `.cli`, `.modes` | Installed command-line runs and per-request switching tests |
| `.greedy`, `.outside` | Six short messages and eight exact copies including tokens outside the draft shortlist |
| `.power`, `.startup`, `.startup-gpu`, `.meta` | Device samples, startup counters, startup device memory and run labels |

The open-ended tests use temperature 0.7, top-p 1 and a 1,536-token output cap. The first three suites use complete replies. Quick mode ran first on the 18 fresh prompts and second on the other two suites. The test was sequential and unblinded, with one sample per prompt and profile.

The other records track the search. `bref` is the first Steady run. `bsmall` and `bprobe` used 65,536 ordinary draft rows and four or five proposals. `bprobe.overlap` recorded 723 verification steps for a temperature diagnostic, excluded from timing. On the first proposal, mean probability overlap changed from 0.7241 at scale 1.0 to 0.7273 at 0.85. Later positions suggested cooler draft distributions. Swift uses 0.8. This diagnostic only guided the choice. Multiple settings changed together.

The `bfly` experiment used six proposals and relaxed verification on every request, including greedy ones. It changed all six greedy prefixes. It remains an experiment. `btight` tested four proposals and a smaller draft on 9B. `fbase` tried the same approach on 4B with a larger GPU allocation than the installed 4B launcher. The [pilot files](pilots/) preserve the final experimental scripts, which evolved across those trials. Use [the installed files](installed/) to reproduce the final comparison.
