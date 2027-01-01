# Reproducing the single-stream experiment

The useful starting points are [the operational guide](install/README.txt), [the comparison](compare.html) and [the source credits](SOURCES.md). This bundle contains the installable scripts and the data from Rake. It excludes weights, virtual environments, private endpoints, compiler binaries and server logs.

## Check the saved evidence offline

Run from the directory containing this file with Python 3.10+ and Bash. No GPU, keys or downloaded packages are needed for these commands.

```bash
python3 -SB -m unittest test_profiles test_ready test_client test_report
python3 -SB review.py
python3 -SB evidence.py --full
```

The reviewer checks case pairing, isolation counters where recorded, stop reasons, token totals, timing order, 12-word repetition and the exact-answer rubric. It rebuilds the [summary](summary.csv), [requests](requests.csv), [paired measurements](paired.csv), [client timings](client.csv), [startup measurements](startup.csv), [task results](checks.csv), [projection comparison](scores.csv) and viewer. The evidence script checks the five original terminal measurements against vLLM counters, the [cold compiler test](compile.csv), installed checks and switching between modes. The raw files under [data](data/) contain the replies. Some are inaccurate, repetitive or incomplete.

## Measure on a server

For the current client, use the [Last Step host setup](../../../midrange/VARIANTS.md#prepare-a-fresh-host). The commands below reproduce the earlier Sprint and Swift experiments.

Use a dedicated Linux account with a working systemd user scope. On Rake, use the installed launcher under `$HOME/qwen35`. Work in a private copy of this directory for the measurements. Use one server and one client at a time. Each run needs an unused label. The server is a foreground process.

```bash
umask 077
home="$HOME/qwen35"
bash "$home/chat9.sh" repeat4 sprint4 >repeat4.log 2>&1
```

In another terminal in the same private directory, wait for the PID file and run the following. The two symlinks point at private files. Keep them out of reports and archives.

```bash
set -e
umask 077
home="$HOME/qwen35"
name=repeat4
ln -s "$home/$name.pid" "$name.pid"
ln -s "$home/$name.local" "$name.local"
python3 -SB startup.py "$name"
python3 -SB waitready.py "$name"
python3 -SB "$home/status9.py" "$name" --wait --memory
python3 -SB cli_check.py "$name" start
python3 -SB wall.py "$name"
python3 -SB interactive.py "$name"
python3 -SB verify_modes.py "$name"
python3 -SB run.py "$name" "${name}five" five vqbi
python3 -SB run.py "$name" "${name}fix" sweep g
python3 -SB run.py "$name" "${name}strict" final bqv
python3 -SB run.py "$name" "${name}blind" blind bqv
python3 -SB run.py "$name" "${name}fresh" new v
python3 -SB cli_check.py "$name" long
python3 -SB audit_tasks.py "$name" gbvq
bash "$home/stop.sh" "$name"
unlink "$name.local"
unlink "$name.pid"
```

For the comparison, change the name, launch `swift4`, and run the blind set before the everyday set with mode order `vqb`. The original experiments alternate the mode order within each set. The sweeps use `run.py` and the verification checks use `verify_modes.py`. The first-command and long-output observations use the installed `ask9.py` via `cli_check.py`. The original `wx` client was deliberately started before HTTP health. It reports the readiness wait separately. The [process timings](wall.py) include starting a new interpreter. The [interactive measurements](interactive.py) run on an open client, from writing a prompt to reading a visible byte. They compare each full response against the separate-process run. The client is local in both cases. SSH and the user’s terminal rendering add their own latency. A per-run monitor sampled whole-device VRAM, clock rate, temperature, power and thermal slowdown approximately every 500 ms with `nvidia-smi`. Sampling times and other workloads varied.

A clean installation needs a compatible NVIDIA driver, Python 3.12 with headers, a C++ compiler, uv and adequate storage for the environment, compiler artifacts and the selected weights. Check [the measured environment](data/hardware.txt). The following optional setup downloads public packages and a checkpoint. It was unnecessary for the Rake trials.

```bash
umask 077
mkdir -p install/{work,config,engine-cache}
uv venv --python /usr/bin/python3.12 install/.venv
uv pip install --python install/.venv/bin/python -r data/requirements.txt
bash prepare.sh q35-4b install/models/q35-4b
```

For this clean copy use `home="$PWD/install"` in both terminals. To run 9B, prepare the corresponding `q35-9b` checkpoint and launch `swift`. Keep the plugin entry point and scripts together. They use version-specific vLLM 0.36.0 interfaces. The previous launchers are in [reference](reference/). Keep separate experiments in private directories. A test wrapper resolves compiler cache roots to their persistent locations because Triton records absolute paths.

## Reading the runs

| Group | Meaning |
|---|---|
| `observed.json`, `initial.txt` | Five client timings supplied by the operator and aggregate vLLM counters read before sending more requests. The counts and token totals match. |
| `idle`, `alternate`, `instold`, `oldfix` | Probes on the existing Swift 4B server. Some call a sampling path for the first time. Their first-use stalls remain in the data. |
| `fiveold`, `oldshort`, `testnew`, `length` | Original 4B settings on the five cheese prompts, short essays, exploratory prompts and a longer output budget. |
| `qs4a*` | Earlier 4B Swift measurements for the 18 everyday prompts and 30 exact-response tasks. These include less process telemetry. |
| `wa` | Six proposals, 36,864 ranked draft tokens, 8-bit target. One early partial trial is preserved as `walast` and excluded from comparisons. |
| `wb` | Four proposals, 40,960 ranked tokens, 4-bit output scores with 64 candidates recomputed. Main Sprint scoring experiment. |
| `wc` | Same draft as `wb`, using the checkpoint’s unmodified tied output weights. Reference for projection comparisons. |
| `wd` | Five proposals, 24,576 ranked tokens, altered draft temperature and relaxed acceptance threshold. The separate `wdmeasure` run compares projections on identical hidden states. Instrumentation makes its timings unsuitable for speed comparisons. |
| `we` | Four proposals, 20,480 ranked tokens, 128 rescored candidates. A private compiler cache withheld selected sampler kernels. |
| `ws`, `wx`, `wy` | Installed Sprint 4B, Swift 4B and Swift 9B. The 9B run checks interoperability, two long prompts, four short essays and the exact-response tasks. |
| `wz` | Installed Sprint 4B with the additional interactive client and the original checkpoint page-release behavior restored. |

To reproduce the smaller 9B comparison, use `swift` for the server. Set the PID and endpoint symlinks and run the same startup recorder, readiness check, first client commands and mode-switch checks. Then run the following before stopping the server.

```bash
python3 -SB run.py "$name" "${name}tail" last v
python3 -SB run.py "$name" "${name}short" short bvq
python3 -SB audit_tasks.py "$name" gbvq
```

Mode `b` means normal block verification, `q` means the old quick sampler or current `--quick --raw`, `v` means current `--quick`, `i` means `--write`, `j` means `--quick --write` and `g` is greedy decoding. The remaining experimental combinations are listed in [run.py](run.py). `strict` in a file name denotes the 18-prompt set. See the mode column for verification and sampling.

The 12 prompts called `new` were used while tuning. The 12 called `blind` were set aside before the installed comparison. The 18 everyday prompts were available throughout. All tests used a loopback endpoint with one streamed request at a time, no prefix cache, thinking disabled, a 4,096-token context and fixed seeds. The 30 short checks cover copying, uppercase conversion, sorting, character reversal, integer arithmetic and JSON. They give little information about the truth of essays.

## Timing and quality definitions

* Total time runs from sending the request to receiving the final stream marker. It excludes starting Python, connecting, separately reported readiness waits and model loading. Use `wall_s` in [client.csv](client.csv) for full command duration including Python and connection overhead.
* The end-to-end rate is total generated tokens divided by total request time. The streaming rate uses changes in cumulative token counts from the first to last reported count over the corresponding interval. Both are pooled rates. Neither is an aggregate across simultaneous clients.
* First reported token and first non-whitespace text can arrive separately. Text gaps are intervals between chunks of visible output. A single chunk can include multiple tokens. First-token measurements are independent of pauses later in the response.
* The duplicate fraction counts all overlapping 12-word sequences, lowercased with Unicode case folding and ignoring punctuation. It is one minus the number of distinct sequences divided by their total. An answer with fewer than 12 words gets zero. A repeated sequence may be appropriate. Paraphrases, incorrect claims and topic drift can pass this measure.
* `wd.trace` holds per-row agreement, count of shared top-20 candidates and total variation distance at temperature 0.7. Rows include positions speculatively scored but never emitted. They are correlated. `eight` and `four` score all rows with 8-bit and 4-bit weights. `corrected` is the implemented 64-candidate update. The `refN` entries substitute scores copied from a full matrix multiplication and represent offline comparisons. Agreement with the reference scores does not establish factual correctness.
* The 8-bit and 4-bit labels describe the output layer in this experiment. Both models already use quantized checkpoints. Only the draft restricts vocabulary. The target evaluates all 248,320 entries. Even with normal verification the two output layers can change the selected text.
* [Startup](startup.csv) includes an approximately half-second polling measurement from process birth, the helper's separate health and probe times, per-scope host memory and swap counters, and sampled device peaks. Reclaimable file pages count towards host memory. The Linux pressure counters are time spent stalled by one or more tasks in the scope. CPU, disk and memory waits can overlap.
* [Startup phases](phases.csv) mark the first samples after the server version message, model load begins, weights finish loading, any checkpoint page release, graph capture and API startup. A phase shorter than the sample interval can be missed. Each interval ends at the event named on its row. The scope can be created slightly before the vLLM process.
* [Device activity](disk.csv) covers only the indicated time windows. The two-second samples come from Linux whole-device counters, including other jobs. Throughput and busy percentages use duration weights. Mean completion times use operation counts. The maximum column is the worst interval average. For a replay, run `python3 -SB disk.py repeat4 sda` in a third terminal during startup, after the PID symlink exists. Use the block device holding the weights on that machine. The sampler exits when `waitready.py` writes its result or the server stops. The command times out after 15 minutes.

## Rebuilding optional pilot inputs

The frozen English list is already included. The index builder uses the tokenizer from the pinned 4B checkpoint.

```bash
uv run --no-project --with wordfreq==3.1.1 --with tokenizers==1.0.1 python -B select_tokens.py "$home/models/q35-4b/tokenizer.json" rebuilt.json --count 40960
cmp rebuilt.json install/swift/rake_swift/freq.json
python3 -SB working_set.py data/hint.json libraries-rebuilt.json
cmp libraries-rebuilt.json install/swift/libraries.json
```

The library hints refer only to offsets inside files of the measured sizes and names. The helper skips missing libraries and files with different sizes. Hints do not pin pages. Use [working_set.py](working_set.py) to record fresh offsets from a running private benchmark owned by the same user, then coalesce the recorded ranges as above.

The [pilot files](pilots/engine/) show the experimental switches. For a separate pilot, copy these scripts to a new Linux directory prepared like the installation above, copy `pilots/freq.json` to `swift/rake_swift/freq.json`, and set the parameters shown in the corresponding `.meta` file before launching `swift4`. The final item in a metadata file is the start timestamp. The pilot scripts evolved during testing. Earlier warmup schedules appear in the recorded `.warm` files. The installed launchers contain no pilot tuning switches. During the first installed Sprint run, a temporary launcher variant allowed Linux to keep clean model pages for reuse. Other workloads reclaimed memory and the next engine still performed substantial disk reads. The release restores checkpoint page release, retains the canonical compiler cache and performs the library-hint memory check inside the optional helper. The sampling and scoring kernels stayed fixed throughout the installed comparison. The status client gained the I/O pressure readout after the two 4B launches. Its new output was tested against the running 9B scope while loading and at readiness.

For a cold-sampler replay use [cold.py](cold.py) in a private pilot directory containing a previously used `engine-cache/triton`. Run `python3 -SB cold.py NAME prepare` and then start the pilot with `P_COLD=1`. Record the ready snapshot with `python3 -SB cold.py NAME ready`, run the eight client calls and pass `after` to record the second snapshot. It creates a separate cache and never drops system pages. Kernel counts depend on the populated source cache. For the optional projection comparison set `P_AUDIT=NAME` on the 4-bit pilot and create an empty `NAME.audit` in its working directory only during `run.py NAME NAMEmeasure final b --cap 96`. Remove that marker afterwards. The instrumentation writes only score comparisons to `NAME.trace`.
