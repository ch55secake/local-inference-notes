# Replaying the 32K to 65K runs

This study targets one private vLLM 0.36.0 endpoint on an SM86 RTX 3060. The archive contains the prompts or their generators, raw serial responses and replay code. It excludes weights, any login credentials and the virtual environment.

## Offline checks

From the repository root, use Python 3.11 or newer. The full check also validates the earlier projects and deterministic client packages.

```sh
python3 -SB midrange/results.py --out /tmp/qwen-summary
python3 -SB midrange/view.py --out /tmp/qwen-files.html
python3 -SB scripts/verify.py
```

The CPU replay rebuilds the deployment logs with their recorded line counts. It recovers the short padding from the initial request digest. For Python snapshots the [ordered layouts](layouts.json) select checked-in source and preserve its file boundaries. Each test then reconstructs the complete chat messages, inputs, expected answers, settings, cache hits and output counters as far as possible without the tokenizer or model. The GPU recorded token counts. The replay checks their internal consistency. Repeating a hardware experiment can produce different text and timings.

### Which worker ran?

[Package digests](snapshots/manifests.json) identify the private worker configurations assembled for this study. A package digest is the SHA-256 of the worker's own sorted `SHA256SUMS` file. It covers every bundled source and launcher. It excludes the external model, vLLM installation, build cache, benchmark harness, logs and any links added after assembly. A staged package alone is no evidence that a measurement completed. Consult the request index for completed calls.

For a recorded research configuration, add `--recorded` to the construction command below. That option restores [the original source fragments](snapshots) when necessary and rejects a different manifest before creating the destination directory. The offline tests rebuild every listed worker. Seven older packages predate consolidation of the source. The `draft`, `tail`, `wide`, `full` and `split` profiles had earlier draft modules. The `split` profile also used an earlier midpoint condition without a later guard against duplicating a reusable endpoint. The `retained` and `aligned` profiles had earlier refresh modules. The default builder uses the maintained code. The deployed Focus clients bundle the standard interface and supervisor separately.

## Hardware setup

Use the [base installation](../rtx3060/qwen35/warm/REPLAY.md) and keep the original service intact. Start in a checkout of this repository on the GPU machine. Set `root` to the absolute path to that checkout. The commands below create one **new** service directory immediately under the prepared `qwen35` directory. Choose a distinct name for each run. Use one server at a time and leave the first terminal open.

```bash
root="$PWD"
profile=recent
folder="$HOME/qwen35/trial-$profile"
python3 -SB midrange/profile_builder.py "$folder" --profile "$profile"
cd "$folder"
sha256sum -c SHA256SUMS
if [ ! -f temperatures.py ]; then cp "$root/midrange/temperatures.py" .; fi
python3 -SB temperatures.py --serve trial
```

This [foreground supervisor](temperatures.py) needs the Linux k10temp, NVMe and NVIDIA sensors on Rake. It stops its own server at the [test limits](CHAT.md#start-the-server). For profiles that require instrumentation, set the documented environment variables in this first terminal before launching the server. The underlying launcher is `bash chat9.sh trial`.

In a second terminal, set `root` and `profile` the same way and use an empty destination. The initial `prime` records are warmup. Each timed group writes its own JSON lines. The command samples total device use with `nvidia-smi` roughly twice a second. It stops if it detects another request. For `aligned` and `recent`, run the standard suite and then the validation suite on the same server. For the original service we restarted a clean `reference` server before validation. The earlier `packed` policy has just the standard suite. The validation command for `followup`, `int8`, `copies`, `copies8`, `edge`, `edge8` and the two client builds runs the same 36 writing tasks and nine lookups with text reuse enabled. Then it repeats 24 Python edit instructions in three files with the ordinary six proposals. The `edge` and `edge8` profiles start with the file boundary and version comparisons, followed by the same standard suite as `copies`. We recorded the boundary tests and the standard measurements in separate GPU sample files on the same worker.

```bash
root="$PWD"
profile=recent
cd "$HOME/qwen35/trial-$profile"
python3 -SB "$root/midrange/capture.py" trial ./first --profile "$profile"
python3 -SB "$root/midrange/capture.py" trial ./validation --profile "$profile" --validation
bash stop.sh trial
```

The full study used a separate scratch tree, a private endpoint, the existing model installation and a systemd scope with swap disabled. The measurement commands ran as the same user as the server. We transferred only study code, source text and results. In a standalone replay, `--source` can instead name a JSON bundle produced with `python3 -SB midrange/source_trials.py /path/to/new.json`.

The [startup reports](data/starts.json) contain the first four status lines printed by `python3 -SB status9.py trial --wait --memory`. The second reference launch is labelled `reference-validation`. These observations carry different amounts of prior compilation, page cache and background work. The timing comparisons always start after warmup.

## Configurations

The [builder](profile_builder.py) creates the following variants. Except for the reference, every variant enables dense retention. The tags in the CSVs match the names in this table. The `aligned` tag is local to this study and differs from the identically named configuration in Note 5.

| Tag | Change under test |
|---|---|
| `reference` | Exact Note 5 long-context service. BF16, 131,072 total tokens and a boundary hint. |
| `dense` | Keep the existing intermediate recurrent states. |
| `draft` | Restrict reads in short proposal calls to the last 4,096 tokens. |
| `tail` | Keep the last sixteen proposal attention outputs on long eligible prefill calls. |
| `full` | Tail optimization with tuned short target launches and full draft context. |
| `split` | Full plus the first and recent draft pages and a conservative midpoint rule. |
| `seven` | Allow midpoint placement up to the last complete intermediate chunk. Support seven proposals as well as two, three, four, six and eight. |
| `retained` | Seven plus a priority update on every eligible cache hit. The original width sweep stopped midway. |
| `aligned` | Update predecessors only on a hit at a full 576-token checkpoint. |
| `packed` | Aligned plus lower eviction priority for intermediate states on a first read, and contiguous BF16 attention during eligible prefills. |
| `recent` | Aligned plus contiguous BF16 attention and an LRU priority update for the last file during a new prefill. |
| `memo` | Recent with exact CPU token reuse in the private chat renderer. The request must enable this feature. |
| `fallback` | Diagnostic pass before Memo. The cache was attached to a combined rendering and encoding step. The HTTP API performed those operations separately and never used the new code. The trace remains for comparison. Replaying Recent exercises the same calculation. |
| `followup` | Memo with a split-KV kernel for short follow-up queries at long context. |
| `int8` | Memo with native per-token, per-head INT8 storage. Use 1,152-token pages and retain the first and three recent pages for short draft reads. The temporary BF16 workspace serves one layer at a time. |
| `copies` | Followup with complete dense pages enumerated in physical stride order during copy-on-write. |
| `copies8` | The same change applied to `int8`. |
| `edge` | Copies with finer checkpoint placement and indexing of completed attention pages at the file boundary. |
| `edge8` | Copies8 with the same two lookups and the 1,152-token page geometry. |
| `grain` | Edge with prefix matching every 32 tokens. The physical page still holds 576 tokens. |
| `history` | Edge with an extra partial path to an older file when switching between three documents. |
| `resident` | BF16, 0.91 GPU memory fraction, paged prefill and a conditional priority refresh for a second file. |
| `trio` | BF16, 0.93 GPU memory fraction, paged prefill and one checkpoint per path. Reserve four draft positions. |
| `anchors` | The `trio` package with an optional request to refresh earlier checkpoints before the two file ends. |
| `spread` | Choose up to four earlier states per file using their positions. The first attempt exposed a priority update across cache namespaces. |
| `isolated` | Clear the saved priority list at each change of cache salt. The independent service launches for the spacing study are labelled `spread0`, `spread1` and `spread2`. |
| `projects` | The four-draft BF16 server from `isolated` with the [three-file client](PROJECTS.md). The second server labelled `projects-ends` used the same package. |
| `during` | The isolated server with the optional [active-file refresh](active_states.py). The two independent service launches use tags `during0` and `during1`. |
| `replay` | Four reserved draft positions, native ReplaySSM with a 32-token buffer and 768-token pages. |
| `offset64`, `offset16`, `offset32` | Match every 64, 16 or 32 tokens on three new logs. The first and last builds reproduce Edge and Grain byte for byte. |
| `span`, `span8` | Six proposals from the source or from MTP, on `edge` or `edge8`. |
| `backoff`, `backoff8` | Start with seven source proposals for edits and fall back to six neural proposals when few tokens are accepted. Use BF16 or INT8 attention. |
| `span13`, `byte13` | Widen the BF16 or INT8 worker to thirteen source proposals with the same fallback rule. |
| `output8` | Repeat the writing and Python tasks on `edge8` with the Output vocabulary in the neural drafter. |
| `steady13` | Refresh the last two complete paths on the thirteen-proposal worker. |
| `hint7` | Use a single MTP prediction to choose weak source matches on the seven-proposal worker. |
| `focus-fast` | Support seven proposals with the weak-match hint and thirteen with the original ranking. Give priority to two paths on both sides of the edit comparison. |
| `focus-edit` | Expose source proposals with fallback to the Focus edit client. |
| `focus-name` | Add a continuation starting at the Python function name and permit CPU text reuse for this layout. |
| `turns`, `dialogue` | Two independent copies of Edge for history and chat tests. |
| `protect` | Instrument the shared file boundary and optionally refresh its priority on a hit. |
| `roots` | Add a second policy for existing paths to the end of each of two files. |
| `focus` | Edge with the interactive file client and the separate user message for edits with a file. |
| `focus8` | Edge8 with the interactive file client and the separate user message for edits with a file. |
| `within`, `within8` | Copies and Copies8 with a testing-only switch and counters for the copy planner. |
| `wide` | Module package for the isolated GPU kernel checks. |

[Combined temperature logs](supervision.csv) cover the foreground monitoring intervals we retained. Each row references its source file. Times are UTC. The CPU field takes the higher reading of the k10temp sensors. GPU and drive temperatures use degrees Celsius, GPU board power uses watts and the fan report gives a percentage. The sampled maximum is a lower bound on the true peak. CPU and drive checks between combined samples are excluded. A cutoff can occur after the main timed trial has finished. The separate [GPU traces](gpu.csv) sample at a different rate and do not measure CPU or drive temperatures.

The [first INT8 indexed edit run](data/edge8/interrupted.trace) stopped after three loads and 60 of the 72 edits when a host CPU temperature sensor crossed our 90°C cutoff. The [GPU sampler](data/edge8/interrupted.gpu) covered that entire run. The [separate cutoff log](data/edge8/sensors.csv) starts mid-run. It records the higher of the two Linux `k10temp` readings for the CPU, the NVMe composite sensor, and NVIDIA’s temperature, fan, power and thermal slowdown reports. The last readings before shutdown were 93.25°C on the CPU, 76.06°C on the GPU and 50.85°C on the NVMe. These thresholds are local test precautions. The server terminated during the next request. The interrupted sequence remains in the request index as `interrupted`. Its observations do not enter the paired timing or edit accuracy results. The first 60 attempts yielded 38 exact functions after removing one enclosing fence. After cooling, we repeated the full edit run from the first archive with the same package checksums on a fresh server. Its [startup](data/starts.json) is labelled `edge8-retest`. The first 63 requests reproduced all 63 previous texts and prefix lengths. Only the uninterrupted run enters the comparison.

The first [three-file test](data/history/truncated.trace) with `history` completed six of its eight requests before another [CPU cutoff](data/history/truncated.csv). The final sample recorded 90.50°C on the CPU, 72.66°C on the GPU and 45.85°C on the NVMe. The [second trial](data/history/retry.trace) reproduced all six replies and hit lengths before a [second interruption](data/history/retry.csv) in the same place. Its last sample showed 90.50°C, 71.47°C and 44.85°C respectively. The request index calls these observations `truncated` and `retry`. We exclude both runs from the policy comparison. Our control process stopped only our own inference process. Other jobs continued running. On a [later launch](data/history/unprimed.csv) build workers started before the first priming request. We stopped the idle server. That launch contributes startup and temperature readings only. On the [next attempt](data/history-opening/firstreads.trace), the client measured both initial reads. We stopped the server while the first return was on hold. We exclude those two requests from the comparison. The timing record ends after the second reply. We separated the [check before the held request](data/history-opening/pending.txt).

The [first four-slot run](data/trio-held/opening.trace) completed the eight requests and then [nine more](data/trio-held/held.trace) in the separate edit test. The client paused before sending the next edit. The [sensor log](data/trio-held/halted.csv) ends at the CPU cutoff of 91.75°C. The GPU read 43.12°C and the NVMe read 41.85°C. The index marks these requests `opening` and `held`. They remain outside the matched comparison. The [path log](data/trio-held/archived.check) covers all seventeen replies.

After the second rotation cutoff, we waited for active runner processes to exit before starting each installed client. The host could still receive builds during a run. For later experiments we also used periods of low CPU temperature and load with one light runner job active. On this shared host later trials use an [optional wait](quiet.py) in our local harness. Set `RAKE_QUIET=1` for the original check. The capture command uses [a small wrapper](checked_trial.py) to check the host before each `run_one` call, including the warmup and audit cases. All wait logs are written in the capture destination. With a runner active and a CPU reading at or above 79°C, delay the next request until four consecutive readings are at most 74°C. Abandon the trial after three minutes of waiting. Starting with the separate three-policy Python comparison, we set `RAKE_WAIT_FOR_BUILD=1` in the measurement harness. This makes an active runner sufficient to delay the next request even if the CPU remains cool. Resuming then requires four consecutive readings at most 74°C with no active runner. It does not cancel a request already submitted. The measurements sum the individual request clocks and exclude those gaps. A separate foreground supervisor samples temperatures throughout each request. It can terminate the server at a cutoff without waiting for a request to finish.

After the second interrupted placement run we tightened the private supervisor again. During later tests it also checked for `Runner.Worker` before launching and on every GPU sample. A new worker or an unreadable process status ends the test server even if the temperature is low. The optional [Projects client](PROJECTS.md) exposes this with `RAKE_YIELD_TO_BUILD=1` in the server terminal. Its separate `RAKE_WAIT_FOR_BUILD` option in the client can defer a new request. Neither option stops a build. These checks can miss a short job between samples.

### Three files in the packaged client

On a new worker, prewarm the generator, then run [the exercise](PROJECTS.md) with `--json` to write one record per visit. We used the packaged `ask9.py` command against its matching server in a temporary working directory, with tracing and the private supervisor. The server and client files were checked against the same manifest. For the control, start a fresh worker and use `--checkpoints ends`. Use `RAKE_TRACE_RETURNS=1` in the server environment to save priority records. The package test rebuilds the sample logs, matches the worker code against the isolated profile, and checks the digest of the package manifest. The [offline replay](client_trials.py) verifies the nine document and query hashes, expected tickets, timing order, cache counts and policy records. An incorrect answer stays incorrect in the table.

We time the Python process separately from the interval the client reports. The sum of the nine command durations includes interpreter startup, file reads and client setup. The checks measure the separate wait before each command. The combined time excludes setup of the test directory, document writes, result formatting and server startup. The [GPU sampling](board.py) starts just before the exercise and ends on exit. We integrate the reported power from the first to the last sample, without extending either edge. This is a different interval from the timestamped HTTP sequences below. The replay checks that it differs from the combined command and check time by less than two seconds.

### Running alongside builds

For trials listed in [shared_host.csv](shared_host.csv) we allowed jobs to start during inference. From the same unpacked profile, replace the server command in the hardware setup with the [shared-host supervisor](shared_run.py). The private test scope on Rake used `MemoryHigh=8G`, `MemoryMax=9600M` and `MemorySwapMax=0`. The regular user launches the worker. The scope must contain the supervisor and its child. The commands assume that `.venv`, `models`, `headers` and `engine-cache` in the working directory already point to the corresponding base installation directories.

```bash
export RAKE_READAHEAD=1 RAKE_LIBRARY_HINTS=1 RAKE_TRACE_COPIES=1
export RAKE_TRACE_PROPOSALS=1  # for the proposal experiments
python3 -ISB "$root/midrange/shared_run.py" run bash swift/launch.sh trial >worker.log 2>&1
```

The supervisor checks the CPU and NVMe between GPU samples. Its local cutoffs are 90°C on the CPU, 70°C on the drive and 80°C on the GPU. It stops the worker on a reported thermal slowdown. The first run, `hint7`, used the same checks in a local wrapper. Each combined sample has a UTC time, worker count from `pgrep -x Runner.Worker`, available host memory in KiB and one-minute load average. Keep the sensor rows as `watch.csv` and host observations as `shared.csv`. The replay checks their timestamps in order. The counts cover startup through shutdown. A sample with a runner says nothing about its CPU use. Short jobs could fall between samples.

In the second terminal use `RAKE_COOL_GAPS=1 RAKE_WAIT_FOR_BUILD=0` with the capture command. Preserve the warmup checks and rename `gaps.log` to `gaps.txt` for offline replay. If the CPU reaches 79°C while a job is running, the next submission waits for four successive readings at or below 74°C. The GPU cooling rule is unchanged. No build process is signalled by this supervisor.

During the seven-proposal INT8 test (`backoff8`), a separate foreground command temporarily limited CPU time for three running CI jobs. Each received up to 60 ms per 100 ms period across its processes. One job ended before a third began. We restored each previous unlimited setting on job or trial exit and verified all three values. [Intervals](data/backoff8/quotas.csv) are recorded to the second in UTC. The worker-seconds in [shared_host.csv](shared_host.csv) count overlapping intervals separately. They do not measure elapsed delay, CPU work lost or job outcomes. During the [thirteen-proposal terminal comparison](data/focus-fast/quotas.csv) two of the same workers had 50 ms per 100 ms period, first for seven seconds, then for part of the 49K and 65K measurements. Both limits expired with the trial or the affected job. We did not change CI settings in the public client or reproduction scripts. Compare methods within each launch. CI load, cooling and clock changes can affect timing comparisons across workers.

### Measuring time between requests

On later launches we also enabled `RAKE_COOL_GAPS=1` in the measurement harness. To enable both checks, export these in the terminal running `capture.py` before the measurement command.

```bash
export RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1
```

Keep [temperatures.py](temperatures.py) importable alongside [quiet.py](quiet.py). Immediately before checking build activity we read all sensors. If the GPU reports at least 67°C we wait for a reading at or below 52°C. There is a one-second delay between checks. After 90 seconds we abandon the trial. These thresholds are local choices to separate sustained periods of GPU load on a shared machine. The independent supervisor remains active during both computation and pauses. During these trials the supervisor stopped our server on a reported GPU temperature of 80°C, CPU reading of 84°C or drive temperature of 70°C. The packaged supervisor uses the limits listed in [the client guide](CHAT.md).

Save `gaps.log` as `gaps.txt` beside the sensor file for the launch. Every line gives the case, initial and final GPU readings, wait count, duration of the check in seconds and its start time on Python’s performance counter. [The offline analysis](elapsed.py) verifies the readings and aligns each case with its request. It excludes the two warmups. An interval runs from the first pre-request sensor check to receipt of the final response and includes time spent on intervening probes, counters, input preparation and any waits for builds. Add the separately measured token count for the first suffix because it precedes that check. Further suffix counts are already in the interval. This measure excludes server startup and preparing the first fixture. The cooling column counts the entire check when it caused a delay. The remaining time includes any holds for builds. These wall clocks refer to this schedule on Rake. A hot GPU at the start of a policy can reflect the previous policy.

### Board energy

[The calculation](board.py) uses the roughly half-second `nvidia-smi` samples in the GPU logs. We estimate energy for whole groups of nine serial visits. These samples cannot resolve the energy of a 100 ms return. For the [unchanged files](data/trio/switches.gpu), use the first request’s start, allowing for its suffix count, and the end of the ninth response. When [cooling checks](elapsed.csv) are recorded, start with the first check as described above. Each interval includes all intervening work and waits. The interval excludes loading the model and preparing the first file.

The GPU clock labels use UTC. Estimate the difference between wall time and the performance counter by the median of the nine recorded pairs. The [table](board.csv) gives their range in milliseconds. On this card the driver describes `power.draw` as the board average over the preceding second. Place each sample half a second before its timestamp. Interpolate linearly between samples and integrate the segments clipped to the interval. Hold the closest reading constant at an uncovered edge. Report that duration. Divide kilojoules by 3.6 for watt-hours. The [NVIDIA manual](https://docs.nvidia.com/deploy/nvidia-smi/index.html#gpu-power-readings) describes the averaging window.

Two sensitivity columns place each sample at the timestamp or one second earlier. A third shows the energy equivalent of a 5 W shift over the whole interval, using the scale mentioned in the installed driver’s query help. These are sensitivity checks, without a statistical interpretation. We subtract no idle power. The separate foreground log supplies peak GPU temperature and fan percentage. Fan speed and board energy cannot establish an acoustic noise level or the temperature of an unsensed component.

### Other interrupted trials

The earlier width test aborted on a cache miss. The current version records the miss for analysis. This makes a new `retained` run longer and can change the cache history of later tests. [Partial output](data/retained/partial.txt) records the boundary of the original run.

## Measurements

| File stem | Design |
|---|---|
| `main` | One fresh log at each of three exact input lengths. Three ticket requests, two transcriptions, three writing tasks, an edit and a restore. Four proposals. |
| `widths` | Three writing prompts and one exact transcription on the most recent 65K log per draft length. Reversed order on alternate prompts. |
| `audit0`, `audit479` | The same 30 short checks under two seeds. |
| `edits`, `cold` | A different log and 12 successive revisions. Cold repeats only the last revision in an independent cache namespace. |
| `rotation` | Three documents in the order A, B, A, B, C, B, A, C. The first reads are 65K, 65K and 32K. |
| `source` | Python defaults at the end, middle and beginning of three file bundles. Each change has a before, edit and restore request. |
| `patches`, `extra` | Append one of [24 functions](../rtx3060/qwen35/stride/placement.json) and an instruction to the 53-file bundle. Rotate four, six and eight drafts. Use seven in a separate pass. |
| `confirm` | Non-round log lengths with new ticket numbers, three questions per log and six writing prompts at each of two temperatures. |
| `pilot`, `follow` | Try four prompt layouts on six initial edits, then the two-message layout on the other eighteen. |
| `second` | Interleave one and two user messages on [24 additional functions](../lookup/tasks.json) at both sizes. Reverse the order at 65K. The 24 functions are repeated across sizes. |
| `writing`, `reverse` | Repeat the six new writing tasks from `confirm` on the same three log files. The first pass gives four drafts the first look at each new instruction. The second reverses each pair and uses a fresh cache namespace. |
| `functions` | Repeat the two-message edits from `second`. Rotate four, six, seven and eight drafts with a balanced first-order design for each of the two sizes. |
| `examples`, `transfer` | Interleave the entire function and a JSON description of changes. Compare exact reconstructed suggestions. The first set repeats `second` and the other uses [twelve patches](../rtx3060/qwen35/stride/patches.json) and [twelve updates](../rtx3060/qwen35/stride/updates.json). |
| `recall` | Two logs per size band, with 17 tickets per log. Ask for one as a first read, then ask for each remaining ticket with one and two user messages in balanced order. Each new question starts without conversation history. |
| `practice` | After loading each Python archive in its own namespace, send 24 two-message edits at six proposals. Score raw text, exact code after removing one fence and wrong outputs that pass the client syntax check. All data stay local and no proposed code runs. |
| `proposals` | Two independent copies of each archive. Alternate six neural and six source proposals on each function. [Trial design](#verified-source-proposals) |
| `endings` | Twelve fresh logs, three cache policies in balanced order, one initial question and two different follow-ups. All use CPU token reuse and distinct GPU namespaces per file and policy. |
| `versions` | Three distinct versions share the same prefix up to the last page. Ask about versions A, A, B, A, C, B, C, A. |
| `recopy` | Warm the same transcription with both proposal counts, then time six pairs for each file. This trace is a second output of the `within` test. |
| `within` | Alternate two ways to enumerate each page during generation in one worker. See [Randomized request pairs](#randomized-request-pairs). |
| `inputs` | On one server, alternate full tokenization and reuse of text pieces. Ask eight independent questions followed by eight conversation turns on a separate file in each band. Repeat with opposite settings in a fresh GPU cache namespace. |

The first request of each file in `functions`, `examples` and `transfer` asks for a default value before the edits. Report that read separately. The two output formats receive equal proposal counts, seeds and output ceilings. The trial measures the time to validate each response in `post_ms`. The row named `estimated_retry` charges both measured requests if and only if the JSON response was rejected by the parser. No request is conditionally reissued during this comparison.

To reproduce the terminal timings, start the packaged server under `python3 -SB temperatures.py --serve demo` and wait for warmup. Before sending other requests run the following commands from the same service directory in a second terminal. Each invocation starts its own interactive client, keeps it open for five questions and captures the actual terminal output. All three runs share the same server. These times include client setup, readiness checks and the question length request where applicable. The token column measures the first positive completion count. The text column measures the first nonblank content. Both use the time when the client starts handling the submitted line as zero. The HTTP trials use their own instrumentation. The terminal output stays separate in `client.csv`.

```bash
for n in 32768 49152 65536
do
    python3 -SB try_file.py trial --size "$n" || exit 1
done > client.txt
```

We also tested an interruption in the installed service during the first Focus8 attempt. Two builds started during startup. We held the launch of the 65K client after the first ten answers, when the temperature began rising. The foreground supervisor then stopped the idle engine on a CPU reading of 90.00°C, with the GPU at 53.09°C. [Partial output](data/focus8/incomplete.txt) ends with the header of the last test, which could no longer reach the stopped server. We kept the [temperature log](data/focus8/incomplete.csv) and [startup report](data/focus8/incomplete-start.txt) separately. Those ten answers do not enter the complete client comparison.

For a separate check of the packaged file client after startup, use a fixture prepared offline in the checkout. Run both commands **from the service directory**. Change the first command's size to 49,152 or 65,536 without commas to test a different file. The check sends a question, rereads an unchanged file, asks a second question using chat history, resets, edits the file, verifies the new ticket and tries to reload an empty file. It uses a private temporary directory and leaves the original source code intact.

```bash
python3 -SB "$root/midrange/check_client.py" --prepare --size 32768 > ./example-input.json
python3 -SB "$root/midrange/check_client.py" trial < ./example-input.json
python3 -SB "$root/midrange/check_client.py" --prepare --function > ./example-edit.json
python3 -SB "$root/midrange/check_client.py" trial --function < ./example-edit.json
```

## CPU tokenization checks

The CPU timing uses the tokenizer in the existing model directory. `token_trial.py` checks 100 deliberately placed line breaks, four inputs requiring fallback and 27 Python prompts. It alternates which path runs first within each file. The second check uses the actual vLLM renderer with text parts in OpenAI format. No GPU weights are loaded. The original CPU timings ran at lower priority on a shared host. To regenerate the checks from the repository with the server's environment activated, set `weights` to the existing model directory.

```bash
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nice -n 15 python -B midrange/token_trial.py "$weights" > token.cpu
python3 -SB midrange/token_match.py > prompts.jsonl
nice -n 15 python -B midrange/token_match.py --tokenizer "$weights" < prompts.jsonl > render.out
grep '^{' render.out > render.check
```

For a service replay, choose `--profile memo` for the baseline or `--profile followup` for short-query splitting and run the standard capture. It uses [input_trial.py](input_trial.py) to add the template setting to the file requests. The two `inputs` sequences use the same questions, the same expected replies in the conversation history and distinct cache salts. The first request in each sequence enables CPU reuse and primes the file. The comparison excludes that read. For a new server, check that the line `Qwen file tokenization cache active` appears on the first eligible request. [Prompt lengths and ID equality](token_match.csv) · [CPU timings](tokenization.csv)

## Kernel checks

Run these with a free GPU and the pinned vLLM environment. Point `profile_dir` at a built `wide` profile and `packed_dir` at a built `packed` profile. The Triton compiler needs the same compiler headers and library paths as the service. Use the path to the virtual environment's Python here. Both `torch` and `vllm` must be importable, so omit `-S`.

```bash
export PYTHONPATH="$profile_dir/swift"
python -B "$root/midrange/kernel_check.py"
python -B "$root/midrange/launch_trial.py"
python -B "$root/midrange/cache_write.py"
python -B "$root/midrange/cache_trial.py"
python -B "$root/midrange/check_pages.py"
python -B "$root/midrange/prefill_check.py"
python -B "$root/midrange/dense_trial.py"
PYTHONPATH="$packed_dir/swift" python -B "$root/midrange/staging_check.py"
PYTHONPATH="$packed_dir/swift" python -B "$root/midrange/short_queries.py"
PYTHONPATH="$followup_dir/swift" python -B "$root/midrange/follow_check.py"
PYTHONPATH="$int8_dir/swift" python -B "$root/midrange/byte_check.py"
```

[Kernel checks](kernels.csv) include shuffled physical pages, BF16 inputs and a comparison of the retained proposal rows. The target test reports medians of eleven event intervals with six calls per graph replay. [Prefill checks](components.csv) use separate graphs with randomized interleaving and one call per replay. Random symmetric W4 group-32 matrices were expanded and compared against the original codes and scales element by element. The `dense` timing inside the component trace assumes data have already been prepared and omits the rearrangement cost. The main comparison charges that cost. These are single-operation timings.

[Verification launches](launches.csv) run six operations per graph replay and report the median of eleven CUDA event intervals. [Short inputs after a cache hit](short_queries.csv) use two operations per replay and seven timed intervals. The order is shuffled within each round. The fixed launch labels give rows, key tile width, warps, stages and split count. The criterion for each query width is the sum of the three long-input medians. We also keep timings at 1,536 tokens to expose short-input regressions. Set `followup_dir` to a built `followup` profile for the [padded checks](follow_checks.csv). The first launch sweep stopped when Python released a CUDA graph during graph capture. We discarded that partial run, reset old graphs explicitly, moved collection outside capture and repeated the sweep.


The [contiguous prefill trial](dense_trial.py) feeds the same BF16 queries, keys and values to vLLM FlashAttention 2, FlashInfer and cuDNN. It measures attention after gathering and excludes the time to pack keys and values. Token-major and head-major variants receive the same values in their respective memory orders. The cuDNN arm requests bottom-right causal alignment on a grouped-query tensor. Before timing, compare the full output to vLLM on the original token-major input. Record a method as unavailable if it cannot run, returns a different shape or dtype, or exceeds 1% relative error in the output norm. Print any exception details on standard error only. Each timing row has nine CUDA event samples in shuffled order. Keep the initial version record and the measurements on stdout in `dense.check`.

### Comparing two INT8 page layouts

[The write check](cache_writes.csv) uses the per-token, per-head vLLM writer for both storage layouts, including ignored slots. It compares every key, value and scale across a five-page cache after writes of 1, 9, 1,187 and 4,032 tokens, and checks a whole-page copy through the vLLM worker. We used both head-major and token-major input buffers with and without extra padding. Each logical page has 1,152 slots for each of four heads.

The read trial uses the BF16 fixture from the verification sweep, orders 576-token pages by the block table, pairs them and shuffles the pairs. It quantizes the same data twice. The usual layout puts a four-byte scale after each 256-byte key and value. [The other layout](cache_layout.py) keeps each head's keys, values and two sets of scales in four contiguous regions within the same page. The byte count is identical. We check that both layouts start with the same INT8 values and scales. A first attempt at the timing wrapper passed the original BF16 inputs with INT8 scales. It failed the numerical check on the first call. We corrected the wrapper, discarded that attempt and reran the trial.

[Read timings](cache_reads.csv) include the existing BF16 dispatcher and both 8-bit layouts. Select a launch by adding its three long-input median times at a given query width. We use the ordinary scale layout for the live INT8 server. Splitting into 32 segments was close to the fastest result at five through eight queries and faster than 64 segments on the short input. Three or four queries use 16 rows per tile. Five through nine use 32 rows. The long INT8 prefill gathers and converts one full layer into contiguous BF16 storage. Only the cache is quantized for this comparison. All servers already use AWQ weights.

Set `int8_dir` to the `int8` service directory for [byte_check.py](byte_check.py). This test uses the installed INT8 writer, randomized pages, padded BF16 queries and an output sentinel. The reference for each call is FlashAttention on those same quantized inputs explicitly multiplied by their scales and converted to BF16. This numerical check isolates the dispatch and data conversion from the effect of quantization itself.

## Where the shared file ends

[The file boundary experiment](end_trial.py) sets `rake_boundary` in the private request arguments. All modes leave the usual last checkpoint untouched when it is already inside the estimated stable prefix. Otherwise `page` requests a checkpoint on the preceding physical page boundary at a multiple of 576 tokens for BF16 or 1,152 for INT8. `state` uses the preceding 64-token position. `both` also lets the full-attention cache index the completed page at that position if the three recurrent groups have saved matching states.

The nine targeted prompts put the ordinary final checkpoint 12 tokens before the end of the input. They cover all nine positions of the proposed checkpoint within a BF16 page once. The INT8 test repeats these exact prompts so it covers only a subset of the 18 possible positions. The offset in each CSV counts tokens from the start of the physical page for that format. The three controls put the ordinary final checkpoint 48 tokens before the end. The question and its margin take about 31 tokens. The 12 files use all six orderings twice. The control is the page rule on the same running server. Review the first and second follow-ups separately. The scheduler can learn a shared prefix during the first follow-up.

[The version test](version_trial.py) puts a ticket near the end of each file. The first BF16 setup stopped before inference because the padding separated two adjacent newlines and changed the token count by one. We counted the padded input again, adjusted the filler and restarted the version test on the same worker. The BF16 telemetry for that test is `fork.gpu`. An initial unrelated lookup reads A. The second request asks for the ticket, then we change the number twice and alternate between versions. For the first appearances of B and C, the replay checks that the matched prefix stops at or before the start of the physical page containing the edit. Each reply is also checked against the expected ticket for its version.

## Copy-on-write

Run the standard suite and validation on each of `followup`, `copies`, `int8` and `copies8`. Use identical model files, launch parameters and hardware. Set `RAKE_TRACE_COPIES=1` in the environment for the two copy variants to log the first CUDA copy's view geometry and launch grid. The logging hook removes itself on that first launch. Store just the JSON following `Cache copy grid ` as `first.json` inside a directory named after the profile. The [captured layouts](data/copies/first.json) and [8-bit layouts](data/copies8/first.json) are sufficient to repeat the isolated test.

Stop the server. Activate the same environment as the service and start in the repository root. The isolated test uses no model. It supplies independent random buffers with the recorded shapes, pitches and element widths, distinct pairs of block IDs, one spare block and a guard after the last block. Both implementations must agree with a third implementation that assigns each logical destination view from its source. The check compares the entire storage, including pitch padding, source blocks, unused blocks and guards. It also compares the exact unions of source and destination spans.

```bash
python -B midrange/copy_trial.py midrange/data/{copies,copies8}/first.json
```

The script warms each path twice and randomly orders the two calls within each of 15 trials per layout. Wall time includes the host planner, transfer of the run list, kernel and final device synchronization. A second test reorders the input views ahead of time so both paths see dense suffixes. [Copy pairs](copy_pairs.csv) match prompt digest, case, temperature, seed, output allowance, draft count and expected answer across servers. [Summary groups](copy_summary.csv) split identical-reuse hits with at most 128 new tokens by divisibility of the reused length by the physical page size. Other groups contain zero hits, longer suffixes and different reuse counts. These are observable request classes. Only the isolated trial counts kernel programs directly.

## Randomized request pairs

Build the two private experiment profiles `within` (BF16) and `within8` (INT8) on the inference host. Run the standard capture for each on a fresh worker. Omit `--validation`. Each service creates its own 40-byte file called `.copy-test.bin` in the service directory. Only the experiment builds contain [the switch](copy_toggle.py). A single client changes its first word **between** requests. The worker counts views, emitted runs, payload and views handled by the ordered planner. The switch runs in both conditions. The published clients contain neither the switch nor the counters.

For each band [within.py](within.py) makes one log with two lengths. Both prompts ask for the same ticket. The second inserts 64 filler tokens before the question. The shorter prompt ends 32 tokens past a multiple of 1,152. With an exact repeat, a match on the 64-token grid should leave 32 new tokens in either case. It should end on a whole page for the shorter prompt and inside a page for the longer one. The service reports the actual reuse. Both calls enable text reuse. Neither supplies a suffix hint.

We first warm both lengths and both paths. Each length then gets 12 pairs of consecutive requests per band, with each routine first six times and the order randomized. We also randomize which length goes first in each round. This gives 72 timed pairs per service. The trace retains the four warmups per band with trial number −1. This tests latency while repeating the same requests. The trials measure timing variation on six prompts per service. They do not sample 72 independent tasks. [Pairs](within_pairs.csv) · [Summaries](within.csv)

### Repeating an exact transcription

In the draft-count sweep, the first request to copy the passage can have a different length of cache hit from a later request. To isolate proposal count, the `within` driver also writes `recopy.trace`. After each file's planner trials, it fixes the planner to memory order, appends the existing transcription instruction and passage, and uses the same namespace. Both four and seven drafts get one warmup. We time six pairs of identical greedy requests per size, assigning each proposal count to the first slot three times in a seeded random order. [The table](recopy.csv) reports exact passage matches, equal reuse, first text and end-to-end time separately. All sizes ask for the same passage. This measures the cost of repeating a fixed output.

## Additional BF16 trials

Each of these trials starts on its own server. Run the standard capture on each. For `trio` also run the separate comparison described below. Use the same 131,072-token request limit, 4,096-token scheduling budget and normal verification as Edge. Keep every request, including cold misses and wrong answers.

* **Finer matching.** Run `grain` on the [same 102 requests](input_trial.py) as Edge. Change `--prefix-match-unit` from 64 to 32 and adjust the three hooks that consume those keys. The model's internal recurrent checkpoint spacing is unchanged. A finer match can therefore require an extra forward pass at an unaligned prompt end. Compare hit lengths and times on all 48 follow-ups with CPU text reuse enabled, then inspect the equal-message counterparts without it. Record the six initial loads separately.
* **Testing different endings.** Run [the new sequence](offset_trial.py) on freshly started `offset64`, `offset16` and `offset32` workers in that order. For each first input of 32,576, 48,768 and 64,960 tokens, read one new log, then change a ticket near the end 16 times. Each revision uses one ending chosen from each successive four-token interval within 64 positions, shuffled with a fixed seed. The reference length is the first question about the middle ticket. After that request, ask for the newly changed ticket and an unchanged early ticket on the same version. The 48 changes and 96 follow-ups each contribute to the comparison. Include failures and measure the three first reads separately. Reused lengths, namespaces, positions, prompt digests, settings and expected digits are checked offline. For `offset16`, repeat the earlier 102 requests after this trial in separate namespaces. This second workload checks the same old endings. Worker order and clock drift remain possible confounders.
* **Switching files.** For `history`, set `RAKE_TRACE_RETURNS=1` in the worker environment. Save the text after `Prior paths ` on each matching log line to `prior.check`. Run [the three-log rotation](rotation.py) and then the [successive edits](edits.py). The control is Edge. Each saved record reports the request length in pages, fallback length in pages, whether the file was revisited and pool size in blocks. Each promotion attempt reports the lengths of the two previous files in pages and how many blocks moved for the longer file. The [policy](revisits.py) identifies a file using its first complete page. It retains keys for at most three files. Two files sharing a first page can be treated as one for priority purposes. An actual cache hit still requires all the usual keys. The initial policy was designed after observing the rotation and uses the last available full-page recurrent checkpoint at or before three fifths of the larger file.
* **Two complete paths.** For `resident`, run the same standard capture and record `prior.check` as for `history`. Raise the memory fraction from 0.88 to 0.91 and release the 256 MiB contiguous prefill workspace by reverting to paged prefill. The [policy](resident.py) counts the attention and recurrent blocks on each of two remembered paths, adds the current input rounded up to pages and leaves eleven more blocks for temporary state and the shared null block. If this estimate fits, refresh the older path first and the more recent one last. The `both` and `short` entries give the estimate, pool size and number of blocks moved on the older path. An estimate controls eviction priority only. vLLM retains responsibility for allocation and matching.
* **Draft reservation.** Run `trio` with the same initial inputs, order, output limits and four proposals per lookup as `resident`. Set `RAKE_TRACE_RETURNS=1` as above. The scheduler now supports up to four proposals, with a four-request maximum and decode graphs adapted to that limit. For the measured single stream the request still uses four. Retain just the last checkpoint per earlier path. Add twenty blocks when estimating the remaining space, counting one extra page, three sets of four draft positions plus two working states per group, and the shared null block. Log the observed number of occupied blocks at the promotion step, pool size and the policy flag on each `busy` line. The hook also checks the live reservation in the first recurrent group.
* **Same-worker control.** Start a fresh copy of the same `trio` package with the same environment. Run `--profile trio --validation` once on this worker. Both policies share this process. [Six fresh logs](switch_trial.py) make two sets of 163,840 input positions, counting each document once. The first has 65,536, 65,536 and 32,768 tokens in the order ABCABCABC. The second has 49,152, 65,536 and 49,152 in the order ABABCACBC. Each visit uses a different question. Run the first set with the previous file refresh only, then with both paths enabled. Reverse this order for the second set. Keep the memory budget, precision, paged prefill and worker fixed. Each arm gets a separate cache salt. Store the new `Prior paths ` lines, stripped of their prefix, in `switches.check`. Check that first visits always reuse zero tokens. The primary measure is the sum of the twelve return times per policy. Also report all eighteen requests per policy including loads. Reversing order helps with warmup, but there are only two sequences.
* **Interleaving Python edits.** Use `--profile isolated --validation` on a new instance with `RAKE_TRACE_RETURNS=1` for [the project test](project_trial.py). We chose these inputs after observing the logs. The three original [Python archives](source_trials.py) share some source files. Each has a different opening line and a different size. Open the three in order of length. Repeat that order with a late default value changed from 120 to 283 in each, then with the original restored. Use a fresh salt per policy. Run one path, two paths with earlier checkpoints, then two paths with no additional checkpoints. This is the reverse of the initial order. The order is fixed. Preserve the additional `Prior paths ` rows as `projects.check`. Keep each visit's time, prefix length and correctness. Identical questions before and after restoring the file have the same digest. Use the phase as well as the digest when identifying a request.
* **Earlier checkpoints.** The [optional hook](anchors.py) can run only when both remembered paths fit. The request sends `rake_anchors=tail` as a string. Before refreshing the two paths, walk backwards from each saved endpoint. For each, refresh at most four earlier existing whole-page checkpoints with all three recurrent groups. Every additional checkpoint uses three blocks. Limit the number on each path to the integer part of the remaining budget divided by six. Record the limit and counts refreshed on the older and more recent path in each `extra` line. The procedure has no information about the position of the next edit. Only vLLM can match a prefix for a later request.
* **Recurrent state.** The original [eight-slot build](data/replay-eight/manifest.txt) with a 16-position ring [failed during startup](data/replay-eight/rejected.txt). On this model vLLM can verify at most eight tokens per step with ReplaySSM, including the target position. The accepted `replay` configuration reserves the four draft positions actually used and specifies `--mamba-backend triton --use-replayssm --replayssm-buffer-len 32`. This keeps the physical page at the intended 768 tokens. Both worker packages are in the [recorded manifests](snapshots/manifests.json). Use the matching physical page size in the attention, indexing and eviction hooks. The draft sees the first page and five recent pages, up to 4,608 tokens. Compare with one plus seven 576-token pages on Edge. Run the 30 main requests, both short audits and the eight-request rotation. Both page geometry and state representation change in this comparison.

### Checking which eviction rule ran

In the first attempt, the request sent a Boolean inside `vllm_xargs`. The vLLM 0.36.0 chat protocol declares numbers and strings there. With the installed validator, JSON `true` became the integer 1 and failed an identity check against Python's `True`. The [worker trace](data/trio/flags.check) shows zero for the flag even when the [request log](data/trio/flags.trace) labels the policy `two`. We cancelled the twelfth request during prefill. All eleven completed requests are indexed as `flags` and excluded from the comparison.

The [corrected client](switch_trial.py) sends an integer zero to prioritise one path. It omits that argument to enable the built-in two-path default. [Two](data/trio/flagtest.check) [checks](data/trio/flagcheck.check) on four independent 16,384-token inputs established which branch ran. The first request after cancellation had no previous path to refresh. To repeat the checks, run `switch_trial.py NAME FILE --check-policy settings` and then `--check-policy check` with a new output file. In the second pair the worker logged four steps disabled, then four enabled with four extra promotions. The offline replay also checks the worker flags and promotion attempts during each third file's first read in the measured comparison.

A subsequent [two-request attempt](data/trio/paused.trace) paused at [04:17:30](data/trio/paused.txt) when the CPU grew hot. The [combined monitor](data/trio/session.csv) peaked at 89.75°C on the CPU. The [separate one-second log](data/trio/interval.csv) caught a 90.50°C chiplet reading at 04:17:35. We manually stopped the waiting client and server. The two replies are indexed as `paused` and excluded. The completed standard capture of eight visits and thirteen revision requests on this worker had already finished before the policy checks began. A fresh process clears GPU and CPU caches before the matched control.

After the completed log comparison on a fresh worker, we [started the Python test](data/trio/unfinished.trace) with just the original two policies planned. All seven completed visits recomputed every token. This prompted the trial of earlier checkpoints. The client [held the eighth request](data/trio/unfinished.txt) at 04:53:26. The [combined log](data/trio-verify/ended.csv) ended at 04:53:51 with a CPU reading of 90.50°C, GPU 47.34°C and drive 45.85°C. These seven observations are labelled `unfinished` and excluded from the policy comparison. The [worker record](data/trio/unfinished.check) covers all seven. The preceding log comparison was already complete.

On the next server we ran `project_trial.py NAME FILE --anchors` with two paths first, then earlier states and then one path. The first two arms completed all nine visits each. We [held the final control](data/anchors/interleaved.txt) when builds arrived. We stopped the client and server before the temperature cutoff. The [combined record](data/anchors/session.csv) peaked at 88.75°C on the CPU. The [one-second CPU log](data/anchors/interval.csv) subsequently reached 96.50°C on the chiplet sensor at 05:13:20, with three workers active. The cooling control value at the same instant was 91.50°C. The two sensors report [different measurements](https://docs.kernel.org/hwmon/k10temp.html). Our [26 completed requests](data/anchors/interleaved.trace) and [worker record](data/anchors/interleaved.check) remain separate. [First comparison](interleaved.csv) uses the two complete arms only. To repeat the three conditions in reverse order on a new identical worker, use `--profile isolated --validation`. This also isolates the priority list as described below.

The original foreground supervisor queried all devices about once every 1.4 seconds. After the manual stop we added [CPU and NVMe checks](temperatures.py) between those queries, aiming for roughly four checks a second. They used the same limits. The deployed change affects monitoring and leaves model settings alone. After the second manual stop, the private experiment supervisor used stricter limits at 84°C CPU and 80°C GPU for the remaining trials, with 70°C for the NVMe. We tested the tighter CPU cutoff using an injected reading and an isolated waiting process. These are experimental stopping rules. The two installed clients retain the documented 90°C and 82°C thresholds.

### Where to keep earlier checkpoints

An [initial launch](data/spread-unprimed/session.csv) was stopped when builds arrived. The first priming request was held, so it contributes to startup and temperature data only.

The [next launch](data/spread-old/session.csv) completed [20 responses](data/spread-old/aborted.trace) on the first triple of files. The client held the next request when builds started. A [CPU reading between combined samples](data/spread-old/aborted.txt) stopped the server at 84.50°C. The last combined sample was at 05:59:42 with the GPU at 46.44°C. These twenty requests are indexed as `aborted`. We excluded them and identified a problem by reviewing [the worker decisions](data/spread-old/aborted.placements). On the first file of the last policy, the worker was still refreshing pages from the prior namespace. A salt had prevented false reuse but the priority list still included earlier files. This could evict useful intermediate states. It also applies to the original paired log study and the first Python test. They measure policies as implemented, with fresh lookup keys and potential priority carryover.

A later launch with the corrected policy completed [six of the nine visits](data/spread-cut/prelude.trace) for the first control. Builds arrived while the sixth visit was finishing. We paused before the next submission. The supervisor stopped this instance at a [combined sample](data/spread-cut/session.csv) of 84.50°C on the highest CPU sensor and 52.09°C on the GPU. These observations are indexed as `prelude` and omitted from the comparison. The final [cooling check](data/spread-cut/pending.txt) belongs to the held request.

[The isolation change](scope.py) clears the one previous path and the short list of remembered files when the request's cache salt changes. It does not empty the cache, change the core matching code or remove any blocks. The replay now requires no previous-file actions on the first request for each salt, no two-path actions on the second and the expected budget checks on the third. The first triple had already been used during inspection. The other two triples were unused.

Run the standard `isolated` capture three times on three fresh workers from the same package with `RAKE_TRACE_RETURNS=1`. Specify `--block 0`, then 1 and 2. The [input order](shift_trial.py) is ABCABCABC within each policy. First open three fresh logs with 32,768, 49,152 and 65,536 tokens. Next replace one job line with a new ticket and ask for that ticket. Finally ask a different question without touching the edited files. Separate salts distinguish all policy runs. The initial questions address a marker in the middle of the file. The final ones address a marker near the end. Positions are drawn in thousandths of the job count from three non-overlapping bands, rotating the assigned band by size. No offset is sent to the cache policy.

Each sequence compares the two-path endpoint rule, the four latest available whole-page states before each endpoint and a [placement rule](placement.py) for a uniformly located edit. Each policy goes first once, second once and last once. Both additional-state rules use the same limit of at most four states per path. The placement rule minimizes the sum of squared gaps among available candidate pages, including the gaps to zero and to the file length rounded up in pages. A uniformly chosen edit falls into a gap in proportion to its length and requires replaying half the gap on average. The exact objective predicts positions replayed under this assumption, without modelling changing per-token cost, eviction during later steps or probability of reuse. The tests deliberately stratify edit positions.

Keep the entries after `Prior paths ` and `Placement ` in files named `shift0.check` and `shift0.placements` for block 0 and similarly for 1 and 2. Placement lines list length, limit, count refreshed, candidate positions and requested positions. An empty set is written as a dash. [The offline check](shift_stats.py) replays the dynamic program, compares it with the nearest available states on those same lists and checks the worker counts. [Unit tests](test_midrange.py) compare the recurrence with enumeration over all candidate subsets for files up to nine pages. Report complete wall times for the nine edited reads per policy. Separate first opens and returns to the edited files. Keep accuracy and ordering information even if the placement with the lowest predicted replay cost is slower.

On the first attempt at block 1, the [build monitor](data/spread1-build/cause.txt) stopped the server as a worker appeared. The last joint reading was [52.84°C on the GPU and 60°C on the hotter CPU sensor](data/spread1-build/build-stop.csv). The client had finished the [three opening reads](data/spread1-build/partial1.trace). Its [next request](data/spread1-build/partial1.txt) was still waiting. These three responses stay outside the complete block and the replay checks the repeated prompts.

We also reconstruct the final priority decisions before each edit. Each file has two intervening visits in the ABC cycle. In the second of those visits, its path is the older one. [Coverage](coverage.csv) reports available, selected and actually reused positions on that path. The approximate location of the first changed line omits the chat template. It is used only in the analysis.

### Refreshing checkpoints during prefill

In the first rotation of the placement experiment, the largest file originally had 114 pages. By the time it first appeared in the list of completed paths, the earliest remaining candidate was on page 84. We designed a separate test of whether a checkpoint can be kept earlier, while the file is still being processed. This is a follow-up prompted by that observation.

Build `--profile during` and use the same trace options as the isolated worker. Use [capture.py](capture.py) with this profile and `--block 0` or `--block 1` on separate fresh servers. Each block has two sequences of nine visits to new logs, with Spread first in block 0 and second in block 1. The alternative also gives priority to up to four materialized checkpoints in the active file. It starts refreshing the previous file when just one has completed. [The worker](active_states.py) uses spare blocks after reserving space for the completed paths. It touches only existing states through the same reference-counted operation as Spread. Its selection has no access to any upcoming request. This changes which states receive priority and when. The attention and recurrent pools have the same capacity.

We fixed edits at one quarter, one half and three quarters of the eligible lines, in that order in the first block. In the second block we used three quarters, one quarter and one half. The 65K file comes last in both blocks. Use the same extraction as above for `keep0.check` and `keep0.placements`, or use `keep1` in the second block. For `keep0.live` or `keep1.live`, preserve the order of both the `saved` lines from the priority trace and the fields after `During prefill`. Save the output of `sha256sum SHA256SUMS` as `manifest.txt`. The replay checks that the baseline had no active promotions, that the new decisions used only positions already reached, and that each choice matches the CPU solution of the spacing problem.

## Verified source proposals

The [trial](span_trial.py) uses two GPU cache namespaces for each of three Python archives. Send the same 24 separate-message edit requests to each namespace, alternating the source of the six draft tokens. Each set of four combinations of call order and namespace takes place six times. We randomize the order using seed 184231 plus the nominal input size. Keep all 72 pairs for the primary comparison. Count any difference in cache hits, replies, or exact suggestions. Bootstrap the 24 functions with their three sizes together for 20,000 draws. Time saved is one minus the ratio of the sums of the two sets of request times.

The target uses greedy block verification. [The hook](source_proposals.py) runs the first MTP forward pass on every step so that it still writes KV entries for the verified history. It then calls the [weighted GPU search](../rtx3060/rake_align.py) with a twelve-token window over the current request. The search only proposes IDs. The target verifies each one. Other requests continue using MTP. Per namespace we time one load, one question to warm both methods and a final question with sampling enabled. These six requests per length remain outside the 48 timed edits. The marker on one sampled request per band tests the greedy guard.

For these experiment profiles set `RAKE_TRACE_PROPOSALS=1` in the worker environment before launch. Capture stdout from the vLLM process and run the standard capture only. The worker logs the proposal count and call count on completion of each marked, eligible request. Save the two integers following each `Source proposals` line in capture order as `routes.check`. Expect 75 entries, including three warmups. The replay checks this list, the request-order design, message digests, settings and per-request verification counters. The order is part of the protocol. Use a new worker for each capture.

### Switching away from copying

We designed this follow-up after the fixed six-proposal run. In the 49K archive, function 06 produced a long assertion in place of the requested function. Both answers reached the same length limit. The source path took 9.86 seconds and the neural path 2.59. The follow-up therefore reuses the original examples for development. A separate terminal comparison uses fresh functions.

Start a new worker with profile `backoff` and `RAKE_TRACE_PROPOSALS=1`. Keep the six-proposal MTP control. The alternative starts by proposing seven prompt tokens per verification round. On this profile, [the scheduler](backoff.py) looks at advances in the number of committed output tokens. It skips the first token and steps without an advance. If 12 recent advances total at most 24 tokens, it requests six proposals for the rest of this answer. Only the original width reaches the lookup hook. At six, ordinary MTP resumes with its cache maintained by the earlier single proposal passes. No synchronization or extra request is required for the decision. The different starting width and the fallback change together. The control and the alternative both keep normal verification.

The standard capture invokes `span_trial.py --backoff` and writes `fallback.trace`. Keep `routes.check` as before and save the two integers after each `Fallback counts` as `fallback.check`. The numbers count calls to lookup and calls to neural drafting after a switch. Asynchronous execution can run ahead of the final verified round. For each request let R denote verified rounds and L lookup calls. The first min(L,R) rounds each use seven proposals and the remainder six. Our [replay](span_stats.py) checks the eight per-position verification counts independently and matches both totals to the proposal counts. The 49K example had 14 verified rounds of seven and 117 of six, giving 800 proposals. Counting seven for all 131 rounds would overstate the work by 117. Check the installed version, query count, trigger and recorded outputs before interpreting results. Replaying a task on a worker with a different maximum proposal length is outside this comparison.

### A wider verification group

To test longer continuations, use the separate BF16 research profile `span13`. The trial keeps the six-token neural control and uses `span_trial.py --thirteen`. It uses the same rule for switching to six MTP tokens. We replace the eight-slot graph reservation with thirteen, retune the target attention tile for groups of 10 to 14 queries and extend the page mapper for the single draft layer. This changes the worker even for control requests. Compare within each launch first. The [builder](longer.py) checks the files before applying the changes. Each group still goes through normal block verification.

### Attention and the INT8 comparison

Run [wide_trial.py](wide_trial.py) with the BF16 `steady13` worker on an otherwise unused GPU. For example, after copying this directory without any data to `../probe`, run the following from that worker with the model environment available.

```bash
PYTHONPATH="$PWD/swift" .venv/bin/python -B ../probe/wide_trial.py > tiles.check
sha256sum ../probe/wide_trial.py ../steady13/SHA256SUMS > source.check
```

The [replay](wide_queries.csv) compares four sequence lengths and four query counts. For each pair it records the installed BF16 kernel and 36 alternatives, with two layouts, six tile configurations and three partition counts. It reuses the same random cache after packing one INT8 copy. Compare the maximum relative difference and the median time for each shape. At fourteen queries, the 32-by-32 INT8 tile with four warps, two stages and 32 partitions took 1.131 ms at 65K. The 64-by-32 choice took 1.559 ms. The `byte13` worker uses the first configuration on its eligible 10–14-query path. This timing covers just one attention operation.

Use `span_trial.py` on `span8`, `--backoff` on `backoff8` and `--thirteen` on `byte13`, each on a fresh INT8 worker with the same full archive schedule and route receipts as the corresponding BF16 launch. These workers use 1,152-token pages. They do not run the two-path BF16 eviction rule. The example in [draft_changes.csv](draft_changes.csv) holds input, placement and instruction fixed. The matched subset also requires the same reused prefix length, exact reply, output length and finish reason. Cross-worker comparisons can also reflect host load and the different page geometries.

### Retaining two files with the wider worker

Use `steady13` with `span_trial.py --thirteen --keep-file` on the same prompts as `span13`. Both routes ask the worker to refresh the two most recently used paths. A path includes the earlier attention pages and the last matching attention and recurrent states. The [hook](active_files.py) moves only existing pages in the eviction queue. It gives no guarantee that either file stays available. The attention settings and 0.88 memory fraction are unchanged.

Keep the eight numbers after each `File checkpoint audit` in `states.check` and the five after each `Active file paths` in `paths.check`. One pair is expected per request including loads and sampled controls. The [offline comparison](span_stats.py) checks each pair against the prompt size, reused prefix and suffix length, counts lost pages, and checks which active paths the worker refreshed. Compare full reloads and total time for both routes. Also compare identical replies with the same hit length across launches.

### Reusing the first neural prediction

The source drafter runs one MTP step each round to advance that cache. In the preceding tests lookup ignored its token. On the BF16 `hint7` worker, [change the ranking](weak_match.py) inside the existing scan. Keep any score of at least fourteen, the value of matching the last two tokens. For a lower score keep only passages starting with that MTP token and add one to their score. This gives an isolated token a chance even when its preceding context had no matches. A weak match cannot beat a strong one since the original scores are even. If the hint is unavailable, use the original rule. If the hint is valid but no source passage qualifies, use that token first and fill the remaining slots as before.

Keep the threshold fixed across archives. Use `span_trial.py --backoff` with the same receipts and warmup as `backoff`. Compare each against the neural control on its own worker, then compare verified rounds at matching replies across the two launches. Count any changed answers separately. Throughput alone can improve if an incorrect answer is easier to copy.

### Both widths in a terminal

Build `focus-fast` and set `RAKE_TRACE_PROPOSALS=1` in the serving terminal. Use a fresh server for each width. The seven-token method uses the first MTP prediction on weak matches. The thirteen-token method passes a zero vocabulary size to the hint check, disabling it. The 13-slot worker retains two paths on all attached edit commands. Its attention cache remains in BF16. Compare the methods separately against six neural proposals on their own launch. The twelve functions come from the earlier Focus Edit trial and are distinct from the 24 in the API comparison.

Run `RAKE_COOL_GAPS=1 python3 -SB try_edit.py trial --compare --json --drafts 13` as `focus-fast` and repeat with `7` as `fast7`. Save stdout in `client.jsonl` with one `stage.gpu` covering the command. Save the same route and fallback receipts as for the API trial, the two path receipts, plus the check log as `client-gaps.txt`. There are 78 commands including the loads. The first two check rows are the short warmup requests. Each source route must have the selected width. Each command must have one priority receipt and one path receipt. Rebuild [both comparisons](edit_stats.py) with the exact same package digest. The interval resamples the twelve functions, keeping all three sizes together.

### Fresh edit commands

Build the matching client with `python3 -SB scripts/export_long.py focus-edit.zip --focus-edit`. Run it beside the existing vLLM installation as explained in [the edit guide](SOURCE-EDITS.md). On a new worker set `RAKE_TRACE_PROPOSALS=1`, then use `RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1 python3 -SB try_edit.py demo --compare --json` to collect `client.jsonl`. Save both worker counter files and the digest of the client manifest. Use the normal private endpoint and a fixed seed of 731. Every timed command starts a fresh Python interpreter.

The [new tasks](edit_cases.py) take twelve functions from the driver and analysis code for this study. They are absent from the three reference archives and distinct from the original 24 functions. Each instruction has a single, specified substitution. Compare the unmodified user function and instruction under both modes at the three lengths. The control uses six neural proposals. The alternative requests seven source proposals with the fallback. Each archive has two cache namespaces. Open it once in each with the same short edit before starting the twelve pairs. A shuffled schedule assigns each combination of order and namespace three times per length. Keep the replies even if they fail the exact check. No model-generated code is executed.

For the main timing use the sum of all command durations, including interpreter launch and file reads. Record client timings, first token, first text, checks, cold starts, replies and reuse separately. Strip at most one outer Python or unlabelled fence before comparing with the expected edit. A failure to match could be a harmless formatting difference. A same-name function passing syntax checks can still be wrong. The examples test small local changes. A comparison that treats 36 measurements as independent would overcount distinct editing tasks.

### Measuring a session with one drafting method

A delay before one interleaved command can be caused by the preceding method. We therefore preselected two complete comparisons on four fresh servers. Extract the identical `focus-edit.zip` for each launch. Set `RAKE_TRACE_PROPOSALS=1` for the server and warm the model with the same two short requests as in the paired exercise. Use the unmodified `try_edit.py` and samples from the extracted client. Run [the session driver](edit_session.py) from that directory with these options.

```bash
RAKE_COOL_GAPS=1 RAKE_WAIT_FOR_BUILD=1 python3 -SB /path/to/midrange/edit_session.py demo --block 0 --mode neural >client.jsonl
```

Use neural then source on block 0 and source then neural on block 1. Each session opens the three files, editing twelve separate functions after each opening command. The first block goes from 32K to 65K. The second reverses the order of both files and functions. Open each namespace once, retain the whole command output and time each run through the final command with a monotonic clock. Keep the pre-command waits and all first loads in this elapsed time. Capture `stage.gpu`, `routes.check`, `fallback.check` and a digest of `SHA256SUMS` as in the interleaved trial. The two counter files are empty on a neural run. Two orders on one host provide a check on the accounting. They cannot establish typical waiting times on other hosts.

### Beginning the answer with a function name

The first twelve command tasks suggested that failure to start with a function could be important. This follow-up has a development panel of those twelve functions and a separate [set of 24 functions](begin_cases.py) fixed before trying the change. The SHA-256 digest of the latter under the serialization in [the driver](begin_trial.py) is `be7bf0972e5888ee1809a5ffc9eb551d649a9d2713eff93a90605df126af0d77`. Each function has one specified change. No complete source or expected function occurs in the three archives. Each target retains the original name. We do not test changes of name, decorated code or multi-function files as the edit target.

Use the same worker package and the same two user messages with the usual instruction, source proposals, fallback and greedy verification. Both commands use [a client derived from Focus Edit](begin_client.py). The extra option supplies the original `def name(` as the start of the final assistant message using `continue_final_message` with `add_generation_prompt` and `echo` disabled. It joins the supplied prefix with the generated continuation once and scores the whole result. No generated program is run. The prefix comes from the input, with no arguments, body or edited text supplied. The completion limit is 768 **generated** tokens for either command. The client does not count the supplied prefix as generated output. Its clock for visible text starts on model content. The CPU block tokenizer only accelerates the control layout. GPU cache reuse is checked separately.

The primary outcome on the 24 additional functions is exact recovery after stripping at most one outer Markdown fence across 72 pairs. Compare total command time over all edits and seconds per exact suggestion. For the paired uncertainty intervals, sample functions with replacement and retain all three sizes together. Report both improvements and regressions and indicate when a parseable function is still wrong. Each of four combinations of order and cache namespace receives equal weight at each length. Exclude the six opening commands from these pairs. Use a new server for each panel.

Starting from the repository root, unpack a copy of the client into the prepared installation. Set `CLIENT` to the extracted Focus Edit directory. The commands below add an alternate client and the additional sample list. The original server files are unchanged.

```bash
NOTES="$PWD"
python3 -SB midrange/begin_client.py "$CLIENT"
(cd midrange && python3 -SB -c 'import begin_cases, json; print(json.dumps(begin_cases.cases(), indent=2))') > "$CLIENT/samples/fresh.json"
cd "$CLIENT"
# The launcher links the parent environment and model directories on first use.
# Run after the client has been started once and stopped.
.venv/bin/python3 -B "$NOTES/midrange/begin_tokens.py" > tokenizer.jsonl
```

Use the vLLM Python environment for the tokenizer check. Before the comparison we rendered both versions of each opening and edit with the local Qwen template. Appending the provided opening added three or four input tokens and kept every original prompt token. The [rendering check](data/begin-fresh/tokenizer.jsonl) covers both panels and six pairs of loads. After startup and warmup, capture the server as for the paired edit commands with `RAKE_TRACE_PROPOSALS=1` in the worker environment. On the client side use the following invocation. Use `fresh` in place of `pilot` on the second worker.

```bash
RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1 python3 -SB "$NOTES/midrange/begin_trial.py" demo pilot >client.jsonl
```

Save the same proposal and fallback counters, command power samples and base package digest as for Focus Edit, plus SHA-256 hashes of `ask_begin.py`, `samples/fresh.json` and the driver (recorded under the name `../probe/begin_trial.py` in `extra.check`). The offline [analysis](begin_stats.py) checks the exact prompt lengths and matching names against the archived tokenizer results.

### Following an actual generated answer

For the `turns` profile, rebuild the unchanged BF16 worker from `edge`. Run [the turn driver](turn_trial.py) as a standard capture. Compare eight writing requests after each of three long logs. First load the log into two cache namespaces, then alternate methods with balanced order and namespace assignments. For each pair the same user asks for an explanation, code or documentation. The next question asks for a six-digit ticket. Each method appends its own visible answer to the request, including when the answer stops at the length cap. The experiment uses greedy decoding with four proposals for both turns.

When thinking is disabled the installed template ends a new user turn with an empty reasoning block in the assistant header. When older messages are rendered, the default omits that empty block. The alternative includes the same fixed empty header before the earlier visible reply and specifies an empty reasoning field when serializing that assistant message. No model reasoning is requested or stored. The first user message, current question and visible response are unchanged. The model now receives a slightly different prompt, which can change its next answer.

The primary measure is time to first text on the ticket follow-up. Record computed and reused prompt tokens, completion time, previous response length, whether the two previous replies matched and any disagreement in the ticket answers. Compare all pairs and identify those with a longer cache hit. Different previous replies or fewer computed tokens alone do not establish a speedup. Include the time taken to generate the preceding answers in a separate total.

After the timed requests, re-encode the first user turn, the actual visible answer and the next conversation with the same server. This pass uses only the tokenizer endpoint.

```bash
RAKE_WAIT_FOR_BUILD=1 python3 -SB "$NOTES/midrange/turn_tokens.py" demo turns.trace >tokenized.jsonl
```

Each [receipt](turn_tokens.py) gives the number of initial tokens common to the next request and the concatenation of the first prompt tokens and re-encoded visible answer. The auditor checks both prompt lengths against server usage and records hashes of both input strings. Re-encoding visible text can differ from the model's original token sequence, especially near whitespace and final stop tokens. Use this measure to diagnose formatting. The timed server counters establish actual reuse.

We attempted the [three-turn trial](dialogue_trial.py) on that same worker. A build arrived after 15 recorded requests, and the supervisor stopped the server. The [interrupted sequence](data/turns/partial-dialogue.jsonl) is replay-checked separately and contributes no paired results. On the first fresh worker another build interrupted the [next attempt](data/dialogue-build/partial-dialogue.jsonl) after 11 requests including the two initial opens. A [second fresh attempt](data/dialogue-build2/partial-dialogue.jsonl) ended midway through the second open when a build arrived. We check both prefixes separately. The complete test starts a fresh, identically configured worker under the name `dialogue` and opens the 65K log once in each namespace before the code questions. In each of eight further pairs, Qwen writes Python code. It chooses the names itself. The second question asks for the name of the first function defined by that particular response. The third asks for its first parameter. We take both references from the first declaration in the original visible text, even if the second answer was wrong. The grader requires a natural stop and just the identifier after trimming whitespace. A missing declaration or parameter is a miss. No one executes the returned code. These questions test retrieval from an answer and make no assertion about the code's quality.

```bash
RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1 python3 -SB "$NOTES/midrange/dialogue_trial.py" demo dialogue.trace
```

The two-turn study and this extension both use four proposals and greedy generation. The code request allows 1,280 tokens and the two identifier questions allow 32 each. Compare stops and answers within each triplet, the number of prompt tokens reused and the time to first text on each turn. Keep all pairs even if the two preceding code blocks differ. Run the CPU tokenizer audit on `turns` after the two-turn timings. It issues no model requests. Use the [capture script](capture.py) for `dialogue` with a new server. Its first two calls load the log, leaving 48 requests in the paired analysis.

### Keeping the terminal open

Finally test the actual [optional chat client](HISTORY.md), without cache namespaces. Use the same BF16 worker after `dialogue`. Copy `ask_history.py`, `dialog.py` and `reload_file.py` from the Focus directory, retaining its server and original client files. The only additions are the missing client files. Check all original SHA-256 sums before proceeding. The original run used a 32K smoke test first with an independent log, asking for migration guidance and a ticket, then sending `:reset` and another ticket question in each history mode.

The [continuous driver](history_trial.py) keeps a single terminal process open per session. It uses two more 49K logs, first testing ordinary history then the variant on one, then reversing that order on the other. First ask for a ticket to warm the attached file. Send `:reset` once. Then alternate four writing requests with four questions about other tickets in the original log. Retain the complete conversation across those eight turns. The client uses greedy decoding, four proposals and up to 1,024 output tokens. Count a ticket match only at a natural stop. Save the actual text and a digest of the ordered history before each turn.

```bash
sha256sum ask_history.py ../probe/history_trial.py >history.check
RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1 python3 -SB ../probe/history_trial.py demo >history.jsonl
```

As in the original run, stage the driver in `../probe` with its dependencies from the repository. The [replay](history_stats.py) uses the agent's printed time to first text, client times and supervisory delays. It pairs turns by file and position. Unlike the independent conversations, a change to any reply can affect every later user request in the same session. Report changes in output length and accuracy with the times. Cache entries from a prior session can survive into the next one. These four conversations test usability on the terminal. They do not isolate just the effect of the header.

### Punctuation and repeated questions

After the pilot at 65K and before the 24 new functions, we kept the two populated cache namespaces and ran [six reply openings](frame_trial.py) on each of the twelve pilot functions. This is an exploratory comparison. We varied the presence of an initial Markdown fence, the function name and an opening parenthesis. All six starts occurred once per task. Each start appeared twice in each of six order positions and six times in either namespace. A few requests repeated the preceding pilot exactly. Count matches on the whole reply after removing at most one enclosing Python fence. The additional syntax-tree comparison parses the reference and suggestion locally with Python and compares the trees without location metadata. It can ignore changes to comments, formatting and literal spelling. No model-generated statement is executed.

Run this after recording the pilot counters, with the same server. Save the subsequent 72 rows of the source and fallback logs separately. The reply-opening comparison is for accuracy. Some requests lost the entire file hit, making its elapsed times unsuitable for comparing the cost of the punctuation.

```bash
RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1 python3 -SB "$NOTES/midrange/frame_trial.py" demo >frames.jsonl
sha256sum ask_frame.py "$NOTES/midrange/frame_trial.py" >frames.check
```

The saved manifest refers to the staged driver as `../probe/frame_trial.py`. Use the same relative name when replaying the artifact checks.

The pilot selected the function name without the opening parenthesis by its exact-match count at 65K. Before either new-function launch, we also rendered all 114 inputs with this shorter prefix. Use `begin_tokens.py --name-only` with the same tokenizer. The client is produced by `python3 -SB midrange/begin_client.py "$CLIENT" --name-only`. In a fresh copy of the Focus Edit directory, rename the generated `ask_name.py` to `ask_begin.py` for the existing driver. Run the same 150-command `fresh` schedule on its own launch and save it as `name-fresh`. The two tests share their 24 target functions. Compare each to its own ordinary control.

### Inspecting the first generated token

Use the original Qwen tokenizer in the directory of the `name-fresh` trial. Make two independent CPU checks. First inspect the last token of each prefix in the full declaration. Then verify every rendered prompt against an encoding from the CPU text cache. The checks cover the entire project, edit and assistant opening.

```bash
.venv/bin/python3 -B "$NOTES/midrange/name_tokens.py" models/q35-4b/tokenizer.json samples/changes.json samples/fresh.json >pieces.jsonl
.venv/bin/python3 -B "$NOTES/midrange/begin_tokens.py" --name-only --check-blocks >blocks.jsonl
```

After the timed name comparison and before stopping that same worker, run both [one-token experiments](next_piece.py). Use the same `fresh` fixtures and an already loaded 65K project namespace. The commands below use the same host checks as the timed comparison.

```bash
export RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1
.venv/bin/python3 -B "$NOTES/midrange/next_piece.py" demo choice >choice.jsonl
.venv/bin/python3 -B "$NOTES/midrange/next_piece.py" demo split >split.jsonl
```

Both experiments use seed 731 with greedy decoding. We shuffled the task order with seed 265144 and balanced the order of the two variants by task index. The first sends a chat request and compares continuing an assistant message immediately before and immediately after the opening parenthesis. The second sends raw tokens to the completions endpoint, including the complete piece from the source in one or more tokens. Check the returned prompt IDs against the input, the exact decoded prompt text and the first generated ID. The [offline checker](name_stats.py) reconstructs the text and compares the receipts with the task, rendered input and original commands. Record the hash of the staged `../probe/next_piece.py` as `choice.check` and `split.check`. Neither diagnostic contributes to command timings.

For the last run build `scripts/export_long.py` with `--focus-name`. The [extension](name_prefill.py) permits the CPU text cache for a two-user conversation continued with the start of one named function. It runs after message rendering. Use a new worker. Stage `samples/fresh.json` as above, copy `ask_name.py` under the name `ask_begin.py`, then run the same 150-command schedule as for `name-fresh`. Record the message `Name continuation eligible for text reuse` once as `cache.check`. Compare all replies and time to the first visible output with the first name trial. Both use the same 24 functions. This is a replication with one change in server settings.

As a control for worker order, start another clean Focus Name worker. Compare the [same named command](name_trial.py) with and without `--no-text-cache` on that one worker. Use the 24 functions and six loads in the same balanced schedule. Between paired requests only the CPU text cache flag and the isolated cache namespace differ. Rotate both the namespace and order. Keep all 72 pairs and record differences in GPU reuse, generated replies, first text and command time. Report the time for the six initial file opens separately.

```bash
RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1 python3 -SB "$NOTES/midrange/name_trial.py" demo >client.jsonl
sha256sum ask_name.py samples/fresh.json ../probe/name_trial.py >extra.check
```

Keep the manifest, route and fallback counts, command power log and eligibility message for `name-cache` just as for `focus-name`. The driver is staged as `../probe/name_trial.py`.

### Keeping access to the shared file

The checkpoint experiment follows the lost file hits during repeated questions. Start an isolated `protect` worker, using the same BF16 configuration and the 24 additional functions from the opening experiment. The [test switch](protect_file.py) raises the priority of up to four existing entries after an exact cache lookup reaches the requested file boundary. The switch never changes the lookup result. For both settings record how many preceding full attention pages are present, whether the attention and three recurrent entries exist at that boundary, and how many inactive blocks were promoted. The diagnostic scan runs in both arms.

We use the [same schedule](protect_trial.py) for both priorities, with a separate cache namespace for each of two sessions and each policy. At each file length each session first opens the project with a small edit. Four more functions per session follow, in three variations each. Ask for a copy, for an edit, then for the same edit with an added instruction about layout. The two sessions alternate. The three sizes use different functions. At 32K and 65K the original priority runs first. At 49K the new one runs first. A repeat at 65K reverses priority order and assignment of functions. This is a stress test of alternation and reuse. It cannot establish how often these stalls occur in ordinary chat.

```bash
RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1 python3 -SB "$NOTES/midrange/protect_trial.py" demo >client.jsonl
```

Record the eight integer fields after `File checkpoint audit` in `states.check` and the ordinary source proposal and fallback counters. The 156 commands include twelve initial opens. Compare subsequent commands by number of complete misses and command time including the misses. Report initial loads and cooling separately. Pair the actual replies and check the expected code. The optional `--repeat` uses fresh namespaces and adds 52 commands.

### Alternating conversations on one log

The [two-file policy](active_files.py) tests whether the entire route to an earlier checkpoint still exists when another session returns. It uses `protect` as its starting point. The new worker, `roots`, exposes both controls to the [chat driver](root_trial.py). With priority disabled the diagnostics run without moving blocks. With priority enabled the worker also remembers up to two existing paths after a request completes. Each covers the attention pages up to the end of the shared input and the three recurrent entries at one usable checkpoint. If the exact boundary is missing the search can move back by up to 17 steps of 64 tokens. A promotion changes only the order of unused entries. A missing path cannot be reconstructed by the policy. When another large prefill needs blocks, the worker renews these priorities while at least 1,024 prompt tokens remain. This policy is for an isolated, single-user worker. The experiment deliberately keeps priority information across both namespaces. Cache hits still use vLLM’s original key checks.

Start at 49K. Compare ordinary eviction with the file policy in that order. Then use a different 65K log (seed increased by 419) and reverse the order. The two runs share one worker. Each setting has two isolated conversation namespaces, each with one initial open and eight pairs of requests, alternating with the other namespace. Repeat the same writing and follow-up prompts from the history study. Both history formats occur in each setting. Check the first two loads per policy for zero reuse. For the remaining requests compare complete misses, time to first visible text and elapsed request time. Compare ticket correctness and exact reply identity separately. Open-ended writing is ungraded. Keep all reloads in the totals. A comparison between the two file sizes also changes the log and order.

```bash
export RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1
python3 -SB "$NOTES/midrange/root_trial.py" demo root49.trace
python3 -SB "$NOTES/midrange/root_trial.py" demo root65b.trace --size 65536 --repeat
```

Stage the driver as `../probe/root_trial.py` and record its SHA-256 in each corresponding `.check`. Extract the eight integers after `File checkpoint audit` from each run into `.before` and the five after `Active file paths` into `.after`. The [audit](root_stats.py) pairs requests, checks input and hit lengths and verifies that the reported boundaries fit the prompts. The two initial opens and sixteen writes per policy supply 36 boundary checks in each run. All 34 priority-enabled requests supply path counts. Keep each worker's warmup and cooling intervals separate from request time.

### Two different files in the terminal

Use [Focus Pair](TWO-CHATS.md) for the [client trial](pair_trial.py). The worker uses the same GPU modules as `roots` and makes the file flag available in chat. Run two fresh servers in succession. The first serves block zero with ordinary eviction and block one with file priority. On the second, enable priority for block zero and use ordinary eviction for block one. Each block uses two distinct logs, one in the 49K band and one at 65K. Each position therefore gets both settings and each worker gets both settings. The four files differ and both workers see the same files, questions and order. Use the usual shared cache without a cache salt. All requests are sequential.

In each block the client starts two separate interactive processes, opens one file per process with a ticket question, then alternates six exchanges per file. An exchange is one open-ended writing question and one ticket lookup. The first four per file start with `:reset` so only the attachment carries over. The last two refer to previous replies in the fourth exchange. There are 26 requests per block. The second block starts with the longer file. Both clients use seed 731, temperature zero, four proposals and a limit of 896 tokens. They differ only in `--keep-file`. Commands do not run any text returned by the model.

Sum the client time for all requests, including both initial reads. Separately report the interval from the first pre-request check to the last reply, including cooldowns. Measure first text before discussing total time as the outputs can differ. Count reloads after each initial read, compare the visible answers and grade all ticket lookups including the four opens per policy. Keep the two file sizes separate in the pair table. Record whole histories by hash and extract the same boundary and priority counts used in the HTTP experiment.

```sh
export RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1
python3 -SB ../probe/pair_trial.py demo --replica 0 >pair.jsonl
# Start a fresh worker in a separate directory for the second command.
python3 -SB ../probe/pair_trial.py demo --replica 1 >pair.jsonl
```

For each replica, stage the driver, `history_trial.py` and the shared probe modules under `../probe`. Record `sha256sum ask9.py ../probe/pair_trial.py ../probe/history_trial.py` in `pair.check`, the eight boundary fields in `pair.before`, the five path fields in `pair.after` and the cooling log including the two warmups in `pair.gaps`. Keep the manifest and power log. The [offline replay](pair_stats.py) reads replicas zero and one in `focus-pair` and `pair-reverse` respectively.

#### Longer replies from the terminal

The first 26 ordinary requests on the first worker had no full misses after the initial reads. We added one [exploratory block](pair_long.py) to test a more demanding sequence. Our first attempt followed the main comparison on the first worker. A build arrived after [24 requests](data/focus-pair/partial-long.jsonl), before the next writing request. That prefix is replayed separately. Use a fresh worker for each full recording, labelled `long-pair0` and `long-pair1`. It uses another pair of distinct 49K and 65K logs, without cache salts. Use the eight tasks, response limit of 1,536 and chat order from the 65K HTTP comparison. The terminal always uses ordinary history. Each writing task starts after a reset, then gets one ticket question. The first worker runs this block without file priority and the second with it. This comparison has 34 requests per policy. Task, history and order differ from the previous test, so its controls and totals stay separate. Neither the generation limit nor the use of a reset can be isolated as a cause of any change.

```sh
RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1 python3 -SB ../probe/pair_long.py demo --replica 0 >long.jsonl
```

Use `--replica 1` on the second worker. Record the same receipts with the stem `long`, appending the driver's hash to `long.check`. Keep only the two warmup checks and this block’s own checks in `long.gaps`. The entire block uses a new pair of logs. We do not pool it with the shorter exchanges.

#### Two 65K files

We specified a [further block](pair_large.py) while the short, reversed run was waiting for CI. The first 24 requests of the interrupted longer run had also shown no full reloads after opening the files. A mixed pair leaves more room than the two 65K namespaces in the HTTP experiment. Replace only the 49K file with a new 65K file. Keep the other 65K file, the unmodified client with ordinary history, the order of requests and the 1,536-token limit from the previous block. The raw `size` field is now a file identifier. A is new and B stays the same. The paired CSV includes both that identifier and the nominal size.

```sh
RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1 python3 -SB ../probe/pair_large.py demo --replica 1 >large.jsonl
```

Use file priority first on a fresh worker (`pair-large1`), then ordinary priority on another (`pair-large0`). Use the stem `large` and append the hash of `pair_large.py` to the preceding list of driver hashes. Count complete misses after opening as the primary outcome. Compare identical writing replies, elapsed time and the ticket checks separately. Changing the log can change output lengths and checkpoint alignment. This comparison cannot isolate memory pressure alone.

A build started during cooling before request 31 of the first attempt with file priority. The guard stopped the server and the client waited before submitting the request. We stopped that client. The [30 completed requests](data/pair-large1-build/partial-large.jsonl), [start of the build](data/pair-large1-build/cause.txt), [hold](data/pair-large1-build/hold.txt) and receipts are preserved separately. Replay checks the delay between the server stop and the client noticing the hold against the last cooling interval. A second build arrived during [startup](data/pair-large1-init/cause.txt) before any requests. Both settings start on fresh workers for the complete comparison. On replay the first 24 mixed and the first 30 large requests agree with their respective reruns on document, history, input and output counts, reused tokens, reply and finish reason. We exclude those prefixes from all estimates.

#### Repeating the 65K comparison

After observing four full reloads in the usual setting, we chose [two previously unused log seeds](pair_repeat.py) and held the prompts, order of requests, 1,536-token limit and reset rule fixed. Start the ordinary worker first and the priority worker second. The primary outcome is the number of full reloads after opening. We will report both sequences even if the effect reverses. Record writing reply agreement, ticket checks, summed first-text waits, total client time and elapsed time on the original clocks. No pooled test treats repeated questions as independent samples.

```sh
RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1 python3 -SB ../probe/pair_repeat.py demo --replica 0 >repeat.jsonl
```

Use `pair-confirm0` and a fresh `pair-confirm1` with `--replica 1`. Append the hash of `pair_repeat.py` to the four preceding drivers after the client and use the stem `repeat`.
