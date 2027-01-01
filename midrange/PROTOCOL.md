# Replaying the 32K to 65K runs

This study targets one private vLLM 0.36.0 endpoint on an SM86 RTX 3060. The archive contains the prompts or their generators, raw serial responses and replay code. It excludes weights, any login credentials and the virtual environment.

[Find an experiment](README.md#find-an-experiment) · [Tables by topic](tables/README.md) · [Client variants](VARIANTS.md) · [Hardware setup](#hardware-setup) · [Trace fields](README.md#reading-the-timing-data)

## Offline checks

From the repository root, use Python 3.11 or newer. The full check also validates the earlier projects and deterministic client packages.

```sh
python3 -SB midrange/results.py --out /tmp/qwen-summary
python3 -SB midrange/view.py --out /tmp/qwen-files.html
python3 -SB scripts/verify.py
```

The first command writes a folder per topic under `/tmp/qwen-summary`. For example, [the main comparison](tables/overview/main.csv) is written to `/tmp/qwen-summary/overview/main.csv`. Without `--out`, the script updates the CSVs in `midrange/tables/`.

The CPU replay rebuilds the deployment logs with their recorded line counts. It recovers the short padding from the initial request digest. For Python snapshots the [ordered layouts](layouts.json) select checked-in source and preserve its file boundaries. Each test then reconstructs the complete chat messages, inputs, expected answers, settings, cache hits and output counters as far as possible without the tokenizer or model. The GPU recorded token counts. The replay checks their internal consistency. Repeating a hardware experiment can produce different text and timings.

### Which worker ran?

[Package digests](snapshots/manifests.json) identify the private worker configurations assembled for this study. A package digest is the SHA-256 of the worker's own sorted `SHA256SUMS` file. It covers every bundled source and launcher. It excludes the external model, vLLM installation, build cache, benchmark harness, logs and any links added after assembly. A staged package alone is no evidence that a measurement completed. Consult the request index for completed calls.

For a recorded research configuration, add `--recorded` to the construction command below. That option restores [the original source fragments](snapshots) when necessary and rejects a different manifest before creating the destination directory. The offline tests rebuild every listed worker. Seven older packages predate consolidation of the source. The `draft`, `tail`, `wide`, `full` and `split` profiles had earlier draft modules. The `split` profile also used an earlier midpoint condition without a later guard against duplicating a reusable endpoint. The `retained` and `aligned` profiles had earlier refresh modules. The default builder uses the maintained code. The deployed Focus clients bundle the standard interface and supervisor separately.

## Hardware setup

Use a [prepared host](VARIANTS.md#prepare-a-fresh-host) and keep the original service intact. Start in a checkout of this repository on the GPU machine. Set `root` to the absolute path to that checkout. The commands below create one **new** service directory immediately under the prepared `qwen35` directory. Choose a distinct name for each run. Use one server at a time and leave the first terminal open.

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

## Experiment procedures

<details>
<summary>Worker profiles and configuration differences</summary>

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
| `rows16` | Test shorter output projection and feed-forward calls in the draft layer on long BF16 reads. |
| `steady13` | Refresh the last two complete paths on the thirteen-proposal worker. |
| `hint7` | Use a single MTP prediction to choose weak source matches on the seven-proposal worker. |
| `focus-fast` | Support seven proposals with the weak-match hint and thirteen with the original ranking. Give priority to two paths on both sides of the edit comparison. |
| `focus-ready` | The Fast package with optional preloading. We ran the same files as `focus-mixed` and again as `pool88`. |
| `laststep` | Let the active file priority rule run even when fewer than 1,024 input tokens remain. |
| `signature` | Use the 90% server to test one static list of Python function declarations before and after the files. |
| `room88`, `room90`, `roomstep` | Test Ready, the larger pool and the final refresh in two continuing conversations. |
| `follow90` | On the 90% worker keep the priority rule active through 73,728 tokens of input. |
| `turn90` | On later chat turns, refresh a checkpoint near the latest prompt end. |
| `prior90` | With the same request and verification settings, stop before the ordinary four-token thinking marker. |
| `fixedturn`, `fixedfile`, `fixedbase` | Replay one fixed history on `turn90`, `follow90` and `pool90` respectively. |
| `alignend`, `alignsafe` | Compare `turn90` and `prior90` on two new logs with chosen question lengths. |
| `alignkey`, `alignwrite` | Account for one more token in the cache key, then request the missing checkpoint during prefill. |
| `head2` | Change only the prefill workspace on `pool90` to process two key and value heads at once. |
| `return90` | Continue the original two conversations on `prior90` for six more switches. |
| `return91` | Repeat the 40 turns with two heads per prefill call and the 0.91 memory fraction. |
| `turn91` | Repeat the 40 turns with the two-head buffer, 0.91 fraction and the `alignwrite` rules. |
| `arrange` | Repeat the 90% server under a new label for two fixed orders of each source snapshot. |
| `pool90` | Raise the memory fraction of the Ready server from 0.88 to 0.90. |
| `recheck` | Add a per-question upper bound on prefix reuse for a control experiment with the 0.88 server. |
| `focus-edit` | Expose source proposals with fallback to the Focus edit client. |
| `focus-name` | Add a continuation starting at the Python function name and permit CPU text reuse for this layout. |
| `turns`, `dialogue` | Two independent copies of Edge for history and chat tests. |
| `protect` | Instrument the shared file boundary and optionally refresh its priority on a hit. |
| `roots` | Add a second policy for existing paths to the end of each of two files. |
| `focus` | Edge with the interactive file client and the separate user message for edits with a file. |
| `focus8` | Edge8 with the interactive file client and the separate user message for edits with a file. |
| `within`, `within8` | Copies and Copies8 with a testing-only switch and counters for the copy planner. |
| `wide` | Module package for the isolated GPU kernel checks. |

[Combined temperature logs](tables/hardware/supervision.csv) cover the foreground monitoring intervals we retained. Each row references its source file. Times are UTC. The CPU field takes the higher reading of the k10temp sensors. GPU and drive temperatures use degrees Celsius, GPU board power uses watts and the fan report gives a percentage. The sampled maximum is a lower bound on the true peak. CPU and drive checks between combined samples are excluded. A cutoff can occur after the main timed trial has finished. The separate [GPU traces](tables/hardware/gpu.csv) sample at a different rate and do not measure CPU or drive temperatures.

The [first INT8 indexed edit run](data/edge8/interrupted.trace) stopped after three loads and 60 of the 72 edits when a host CPU temperature sensor crossed our 90°C cutoff. The [GPU sampler](data/edge8/interrupted.gpu) covered that entire run. The [separate cutoff log](data/edge8/sensors.csv) starts mid-run. It records the higher of the two Linux `k10temp` readings for the CPU, the NVMe composite sensor, and NVIDIA’s temperature, fan, power and thermal slowdown reports. The last readings before shutdown were 93.25°C on the CPU, 76.06°C on the GPU and 50.85°C on the NVMe. These thresholds are local test precautions. The server terminated during the next request. The interrupted sequence remains in the request index as `interrupted`. Its observations do not enter the paired timing or edit accuracy results. The first 60 attempts yielded 38 exact functions after removing one enclosing fence. After cooling, we repeated the full edit run from the first archive with the same package checksums on a fresh server. Its [startup](data/starts.json) is labelled `edge8-retest`. The first 63 requests reproduced all 63 previous texts and prefix lengths. Only the uninterrupted run enters the comparison.

The first [three-file test](data/history/truncated.trace) with `history` completed six of its eight requests before another [CPU cutoff](data/history/truncated.csv). The final sample recorded 90.50°C on the CPU, 72.66°C on the GPU and 45.85°C on the NVMe. The [second trial](data/history/retry.trace) reproduced all six replies and hit lengths before a [second interruption](data/history/retry.csv) in the same place. Its last sample showed 90.50°C, 71.47°C and 44.85°C respectively. The request index calls these observations `truncated` and `retry`. We exclude both runs from the policy comparison. Our control process stopped only our own inference process. Other jobs continued running. On a [later launch](data/history/unprimed.csv) build workers started before the first priming request. We stopped the idle server. That launch contributes startup and temperature readings only. On the [next attempt](data/history-opening/firstreads.trace), the client measured both initial reads. We stopped the server while the first return was on hold. We exclude those two requests from the comparison. The timing record ends after the second reply. We separated the [check before the held request](data/history-opening/pending.txt).

The [first four-slot run](data/trio-held/opening.trace) completed the eight requests and then [nine more](data/trio-held/held.trace) in the separate edit test. The client paused before sending the next edit. The [sensor log](data/trio-held/halted.csv) ends at the CPU cutoff of 91.75°C. The GPU read 43.12°C and the NVMe read 41.85°C. The index marks these requests `opening` and `held`. They remain outside the matched comparison. The [path log](data/trio-held/archived.check) covers all seventeen replies.

After the second rotation cutoff, we waited for active runner processes to exit before starting each installed client. The host could still receive builds during a run. For later experiments we also used periods of low CPU temperature and load with one light runner job active. On this shared host later trials use an [optional wait](quiet.py) in our local harness. Set `RAKE_QUIET=1` for the original check. The capture command uses [a small wrapper](checked_trial.py) to check the host before each `run_one` call, including the warmup and audit cases. All wait logs are written in the capture destination. With a runner active and a CPU reading at or above 79°C, delay the next request until four consecutive readings are at most 74°C. Abandon the trial after three minutes of waiting. Starting with the separate three-policy Python comparison, we set `RAKE_WAIT_FOR_BUILD=1` in the measurement harness. This makes an active runner sufficient to delay the next request even if the CPU remains cool. Resuming then requires four consecutive readings at most 74°C with no active runner. It does not cancel a request already submitted. The measurements sum the individual request clocks and exclude those gaps. A separate foreground supervisor samples temperatures throughout each request. It can terminate the server at a cutoff without waiting for a request to finish.

After the second interrupted placement run we tightened the private supervisor again. During later tests it also checked for `Runner.Worker` before launching and on every GPU sample. A new worker or an unreadable process status ends the test server even if the temperature is low. The optional [Projects client](PROJECTS.md) exposes this with `RAKE_YIELD_TO_BUILD=1` in the server terminal. Its separate `RAKE_WAIT_FOR_BUILD` option in the client can defer a new request. Neither option stops a build. These checks can miss a short job between samples.

</details>

<details>
<summary>Three-file trials, competing builds, energy and interruptions</summary>

### Three files in the packaged client

On a new worker, prewarm the generator, then run [the exercise](PROJECTS.md) with `--json` to write one record per visit. We used the packaged `ask9.py` command against its matching server in a temporary working directory, with tracing and the private supervisor. The server and client files were checked against the same manifest. For the control, start a fresh worker and use `--checkpoints ends`. Use `RAKE_TRACE_RETURNS=1` in the server environment to save priority records. The package test rebuilds the sample logs, matches the worker code against the isolated profile, and checks the digest of the package manifest. The [offline replay](client_trials.py) verifies the nine document and query hashes, expected tickets, timing order, cache counts and policy records. An incorrect answer stays incorrect in the table.

We time the Python process separately from the interval the client reports. The sum of the nine command durations includes interpreter startup, file reads and client setup. The checks measure the separate wait before each command. The combined time excludes setup of the test directory, document writes, result formatting and server startup. The [GPU sampling](board.py) starts just before the exercise and ends on exit. We integrate the reported power from the first to the last sample, without extending either edge. This is a different interval from the timestamped HTTP sequences below. The replay checks that it differs from the combined command and check time by less than two seconds.

### Running alongside builds

For trials listed in [shared_host.csv](tables/hardware/shared_host.csv) we allowed jobs to start during inference. From the same unpacked profile, replace the server command in the hardware setup with the [shared-host supervisor](shared_run.py). The private test scope on Rake used `MemoryHigh=8G`, `MemoryMax=9600M` and `MemorySwapMax=0`. The regular user launches the worker. The scope must contain the supervisor and its child. The commands assume that `.venv`, `models`, `headers` and `engine-cache` in the working directory already point to the corresponding base installation directories.

```bash
export RAKE_READAHEAD=1 RAKE_LIBRARY_HINTS=1 RAKE_TRACE_COPIES=1
export RAKE_TRACE_PROPOSALS=1  # for the proposal experiments
python3 -ISB "$root/midrange/shared_run.py" run bash swift/launch.sh trial >worker.log 2>&1
```

The supervisor checks the CPU and NVMe between GPU samples. Its local cutoffs are 90°C on the CPU, 70°C on the drive and 80°C on the GPU. It stops the worker on a reported thermal slowdown. The first run, `hint7`, used the same checks in a local wrapper. Each combined sample has a UTC time, worker count from `pgrep -x Runner.Worker`, available host memory in KiB and one-minute load average. Keep the sensor rows as `watch.csv` and host observations as `shared.csv`. The replay checks their timestamps in order. The counts cover startup through shutdown. A sample with a runner says nothing about its CPU use. Short jobs could fall between samples.

In the second terminal use `RAKE_COOL_GAPS=1 RAKE_WAIT_FOR_BUILD=0` with the capture command. Preserve the warmup checks and rename `gaps.log` to `gaps.txt` for offline replay. If the CPU reaches 79°C while a job is running, the next submission waits for four successive readings at or below 74°C. The GPU cooling rule is unchanged. No build process is signalled by this supervisor.

During the seven-proposal INT8 test (`backoff8`), a separate foreground command temporarily limited CPU time for three running CI jobs. Each received up to 60 ms per 100 ms period across its processes. One job ended before a third began. We restored each previous unlimited setting on job or trial exit and verified all three values. [Intervals](data/backoff8/quotas.csv) are recorded to the second in UTC. The worker-seconds in [shared_host.csv](tables/hardware/shared_host.csv) count overlapping intervals separately. They do not measure elapsed delay, CPU work lost or job outcomes. During the [thirteen-proposal terminal comparison](data/focus-fast/quotas.csv) two of the same workers had 50 ms per 100 ms period, first for seven seconds, then for part of the 49K and 65K measurements. Both limits expired with the trial or the affected job. We did not change CI settings in the public client or reproduction scripts. Compare methods within each launch. CI load, cooling and clock changes can affect timing comparisons across workers.

The [first thirteen-proposal INT8 launch](data/byte13-cut/sensors.csv) reached 90°C on the CPU while waiting to submit its first warmup edit. The GPU was at 43.66°C. The supervisor stopped the worker. We terminated the waiting measurement process and kept [two initial reads](data/byte13-cut/partial-loads.jsonl) apart from the measured sequence. The last sensor record has no corresponding load sample because the supervisor checks the limit first. The [three short CI limits](data/byte13-cut/after-cut.csv) began three seconds after the cutoff and ended twelve seconds later. No request ran during those limits.

The repeated launch used the identical manifest and a fresh endpoint. We first limited the two remaining CI workers to 50 ms of each 100 ms period and waited for four CPU readings at or below 79°C. This [interval](data/byte13/quotas.csv) includes a short period before the supervisor's first sample. The GPU, CPU and drive cutoffs remained in place. Both the interrupted opening and the fresh run count in startup measurements. Only the fresh run contributes to comparisons of code edits.

During the [file preload experiment](data/focus-ready/quotas.csv), two further active CI jobs each received up to 90 ms per 100 ms period for 95 seconds. Once those limits expired, the CPU reached 88°C. A second interval for the same jobs allowed 70 ms per period for 585 seconds. We checked the original settings after both. This can slow unrelated builds on the machine. No quota operation is part of the client.

In the subsequent mixed attempt the three jobs then running were each limited to 50 ms per 100 ms for 110 seconds. All three previous settings were restored at 22:35:48 UTC, twelve seconds before the CPU cutoff. Two jobs remained active. On the new server we limited those jobs to 45 ms per 100 ms from 22:37:37 to 22:48:37 UTC. The [two overlapping bounds](data/focus-mixed/quotas.csv) include initial cooling before the first combined reading. We verified release of both limits. No CI task was explicitly cancelled.

For `pool90` we temporarily limited the two active jobs to 70 ms each per 100 ms from 22:49:41 to 22:56:41 UTC. The [intervals](data/pool90/quotas.csv) cover command capture and the server exit immediately after the last combined reading. The host began the new launch without these limits. We reinstated limits after observing CPU readings above 83°C. The foreground process restored both prior values on exit.

In the [second 0.88 run](data/pool88/quotas.csv) two jobs initially received 60 ms per 100 ms. Both limits ended with those jobs. During the second layout trial we applied 55 ms limits to three replacement jobs and a 50 ms limit to another that started while that trial was active. The foreground process restored each original setting on job or trial exit. These jobs can run concurrently.

The [fresh-read comparison](data/recheck/quotas.csv) covered three sizes on a single launch. During overlapping CI work, temporary limits ranged from 47 to 70 ms per 100 ms per affected worker. We allowed more CPU time as jobs finished. Each interval ended at a deadline or when the process it tracked exited. The foreground supervisor checked and restored the previous setting. We include the duration of each interval in [shared_host.csv](tables/hardware/shared_host.csv) and retain the overlapping intervals in the worker's own directory. The benchmark command and reply clocks include contention during requests.

During the [signature launch](data/signature/quotas.csv) the two initial jobs ended. Other jobs started and some limits expired or were replaced between commands. CPU time per affected worker ranged from 21 to 70 ms per 100 ms. The shortest allowance of 21 ms covered eleven seconds. We restored and verified the unlimited values. The supervisor recorded a CPU peak of 89.5°C while limits were being restored and a GPU peak of 72.38°C. Ten pauses for CPU load added 221.111 seconds outside command timers.

For the declaration, body and question-wording comparisons we saved [two clock pairs](data/signature/clock.json) from the launch's two initial priming requests. Preserve `case`, `epoch`, `start` and `end` from each line of `prime.trace` as a JSON array. Use the same method for the [file-order launch](data/arrange/clock.json). The board sampler starts before the driver loads Python and parses the source. In the declaration run the overall sampling period exceeded the time from first attachment preparation to last command by 3.535 seconds. An initial check expected this difference to be under two seconds. The replay now uses the independent clock pairs to check both boundaries. The first GPU sample should follow priming and cover the beginning of the commands within one sampling interval. The last must be within a second of the last command ending. These checks leave all command times intact.

An [initial file-order launch](data/arrange-start/cause.txt) stopped while loading the checkpoint. The external process used to count workers timed out after two seconds. We saved the [38 sensor samples](data/arrange-start/sensors.csv), [37 completed worker counts](data/arrange-start/workers.csv) and [three CPU intervals](data/arrange-start/quotas.csv). The final sensor line precedes the failed count. No prompts or startup measurements came from this attempt. Starting with the repeat, [the foreground supervisor](shared_run.py) counts process names directly from the numeric entries in `/proc` on Linux. Processes that have exited since the listing are skipped. The independent temperature and memory checks remain in force.

In the [repeated layout run](data/arrange/quotas.csv), several replacement CI jobs started and exited while two other jobs continued. The per-job limits ranged from 36 to 42 ms per 100 ms. A worker that completed in the same recorded second as the start of its limit has a duration below the resolution of this log. The explicit `under_one_second` entry counts towards the number of limits and contributes zero whole seconds to the sum. The record retains both original timestamps. We logged the 30-second wait before submitting the 65K question about `wait_read` separately from the client time.

Two CI jobs also ran during the [final prefill test](data/laststep/quotas.csv) and [combined file and index test](data/joined/quotas.csv). Each job could receive 51 ms per 100 ms during the former test and 49 ms per 100 ms during part of the latter. When one of the two jobs ended, its limit was restored. After 31 further seconds we released the remaining limit early. All three CI services showed the original unlimited setting. The model continued running. Two subsequent jobs began during the 65K block and the host CPU reached 87.75°C. We gave those jobs 44 ms per period until the commands finished or their workers exited.

For the [first 90% two-chat run](data/room90/quotas.csv), two active jobs each had 44 ms per 100 ms while the server ran. All 276 combined samples overlapped at least one CI job. There was one 20-second CPU wait. On the [next launch](data/room88-cut/quotas.csv), two active jobs had the same limits and a third briefly had 34 ms per 100 ms. A separate Rust build was running outside those service groups. The supervisor [stopped vLLM](data/room88-cut/cut/cause.txt) when a CPU sensor reached 90.25°C during the wait before the third prompt. The last combined reading had the GPU at 46.47°C. The last two limits on the server ended with that stop. The third ended when we terminated the waiting client nine seconds later. No jobs were cancelled. We verified all three unlimited values, preserved the [first two opens](data/room88-cut/partial-opens.jsonl) separately and excluded them from the completed runs. We count only completed pauses in the shared-host table. The [unfinished wait](data/room88-cut/hold.txt) began 13 seconds before the cutoff.

During the [complete 88% run](data/room88/quotas.csv), two CI jobs had 43 ms of CPU time per 100 ms. One limit ended with the job. The other ended with the server after the preparation timing run. The recorded 410 samples each included at least one CI job.

The [final refresh on the same chats](data/roomstep/quotas.csv) overlapped CI for 498 of 504 samples. Each of the two active jobs had 48 ms per 100 ms from the start of its limit to the end of the server. All three services returned to their original settings. The three CPU holds added 64.03 seconds, included in the reported time for checks and waits.

The [longer interval](data/follow90/quotas.csv) overlapped at least one CI job at all 208 samples. Two active jobs had 40 ms per 100 ms until the server stopped. A third had 35 ms per period until the driver finished. The service limits were restored before the next run.

During [the recent-prompt trial](data/turn90/quotas.csv) each of three CI jobs had 35 ms per 100 ms. During [the first replay](data/fixedturn/quotas.csv) two active jobs had 53 ms each. The [marker-aware repeat](data/prior90/quotas.csv) used two temporary limits of 58 ms and a shorter one at 32 ms for a third job. The [replay with file priority](data/fixedfile/quotas.csv) used two limits at 61 ms. The limits ended with the active job, the measurement driver or the server. All three service values returned to their original unlimited settings between these launches.

The first baseline replay ran without job limits. After [23 completed requests](data/fixedbase-cut/partial-replay.jsonl), the driver entered a hold. The supervisor stopped the model at a CPU reading of 90.25°C. The last complete combined sample showed 87°C. All 23 answers agreed with the recording. We excluded them from the comparison and started a fresh worker from turn one. The [partial run](data/fixedbase-cut/cut/cause.txt) has its own sensor logs. The remaining GPU samples include the idle period before the waiting client exited.

During the [replacement baseline](data/fixedbase/quotas.csv) three jobs each had 35 ms per 100 ms. One limit ended with the job after 61 seconds and the other two ended with the server. All 270 combined readings overlapped a CI job. The original recording and the replacement had identical answers and reuse counts. The largest combined GPU and CPU readings on the replacement were 72.19°C and 76°C respectively.

### Measuring time between requests

On later launches we also enabled `RAKE_COOL_GAPS=1` in the measurement harness. To enable both checks, export these in the terminal running `capture.py` before the measurement command.

```bash
export RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1
```

Keep [temperatures.py](temperatures.py) importable alongside [quiet.py](quiet.py). Immediately before checking build activity we read all sensors. If the GPU reports at least 67°C we wait for a reading at or below 52°C. There is a one-second delay between checks. After 90 seconds we abandon the trial. These thresholds are local choices to separate sustained periods of GPU load on a shared machine. The independent supervisor remains active during both computation and pauses. During these trials the supervisor stopped our server on a reported GPU temperature of 80°C, CPU reading of 84°C or drive temperature of 70°C. The packaged supervisor uses the limits listed in [the client guide](CHAT.md).

Save `gaps.log` as `gaps.txt` beside the sensor file for the launch. Every line gives the case, initial and final GPU readings, wait count, duration of the check in seconds and its start time on Python’s performance counter. [The offline analysis](elapsed.py) verifies the readings and aligns each case with its request. It excludes the two warmups. An interval runs from the first pre-request sensor check to receipt of the final response and includes time spent on intervening probes, counters, input preparation and any waits for builds. Add the separately measured token count for the first suffix because it precedes that check. Further suffix counts are already in the interval. This measure excludes server startup and preparing the first fixture. The cooling column counts the entire check when it caused a delay. The remaining time includes any holds for builds. These wall clocks refer to this schedule on Rake. A hot GPU at the start of a policy can reflect the previous policy.

### Board energy

For [two-file sessions](tables/hardware/session_power.csv) we use the full, separately recorded GPU trace for each workload. Read `mixed.gpu`, `varied.gpu` or `chat.gpu` as appropriate. The copy under the corresponding workload has to match byte for byte. Integrate the reported board power between successive sample timestamps by the trapezoid rule. The left and right rectangle sums serve as a cross-check. We do not estimate the power before the first sample or after the last one. Check the sampled duration against the command log, from the first pre-command check to the end of the final response. The two clocks must agree to within two seconds. This interval includes waits for the GPU to cool and any delays for CPU load. The mean is the integral divided by sampled time. We have no wall meter or per-process power readings. Report watt-hours for each full sequence, without attributing a single sample to a short prompt. The following nine-visit analysis uses a different clock alignment because it divides a continuous recording into smaller groups.

[The calculation](board.py) uses the roughly half-second `nvidia-smi` samples in the GPU logs. We estimate energy for whole groups of nine serial visits. These samples cannot resolve the energy of a 100 ms return. For the [unchanged files](data/trio/switches.gpu), use the first request’s start, allowing for its suffix count, and the end of the ninth response. When [cooling checks](tables/hardware/elapsed.csv) are recorded, start with the first check as described above. Each interval includes all intervening work and waits. The interval excludes loading the model and preparing the first file.

The GPU clock labels use UTC. Estimate the difference between wall time and the performance counter by the median of the nine recorded pairs. The [table](tables/hardware/board.csv) gives their range in milliseconds. On this card the driver describes `power.draw` as the board average over the preceding second. Place each sample half a second before its timestamp. Interpolate linearly between samples and integrate the segments clipped to the interval. Hold the closest reading constant at an uncovered edge. Report that duration. Divide kilojoules by 3.6 for watt-hours. The [NVIDIA manual](https://docs.nvidia.com/deploy/nvidia-smi/index.html#gpu-power-readings) describes the averaging window.

Two sensitivity columns place each sample at the timestamp or one second earlier. A third shows the energy equivalent of a 5 W shift over the whole interval, using the scale mentioned in the installed driver’s query help. These are sensitivity checks, without a statistical interpretation. We subtract no idle power. The separate foreground log supplies peak GPU temperature and fan percentage. Fan speed and board energy cannot establish an acoustic noise level or the temperature of an unsensed component.

### Other interrupted trials

The earlier width test aborted on a cache miss. The current version records the miss for analysis. This makes a new `retained` run longer and can change the cache history of later tests. [Partial output](data/retained/partial.txt) records the boundary of the original run.

</details>

<details>
<summary>Workload definitions, trace names and CPU tokenization</summary>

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

To reproduce the terminal timings, start the packaged server under `python3 -SB temperatures.py --serve demo` and wait for warmup. Before sending other requests run the following commands from the same service directory in a second terminal. Each invocation starts its own interactive client, keeps it open for five questions and captures the actual terminal output. All three runs share the same server. These times include client setup, readiness checks and the question length request where applicable. The token column measures the first positive completion count. The text column measures the first nonblank content. Both use the time when the client starts handling the submitted line as zero. The HTTP trials use their own instrumentation. The [terminal timings](tables/overview/client.csv) are recorded separately.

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

For a service replay, choose `--profile memo` for the baseline or `--profile followup` for short-query splitting and run the standard capture. It uses [input_trial.py](input_trial.py) to add the template setting to the file requests. The two `inputs` sequences use the same questions, the same expected replies in the conversation history and distinct cache salts. The first request in each sequence enables CPU reuse and primes the file. The comparison excludes that read. For a new server, check that the line `Qwen file tokenization cache active` appears on the first eligible request. [Prompt lengths and ID equality](tables/prefix-reuse/token_match.csv) · [CPU timings](tables/prefix-reuse/tokenization.csv)

</details>

<details>
<summary>Kernel measurements, memory use and INT8 layouts</summary>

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

[Kernel checks](tables/attention/kernels.csv) include shuffled physical pages, BF16 inputs and a comparison of the retained proposal rows. The target test reports medians of eleven event intervals with six calls per graph replay. [Prefill checks](tables/attention/components.csv) use separate graphs with randomized interleaving and one call per replay. Random symmetric W4 group-32 matrices were expanded and compared against the original codes and scales element by element. The `dense` timing inside the component trace assumes data have already been prepared and omits the rearrangement cost. The main comparison charges that cost. These are single-operation timings.

[Verification launches](tables/attention/launches.csv) run six operations per graph replay and report the median of eleven CUDA event intervals. [Short inputs after a cache hit](tables/attention/short_queries.csv) use two operations per replay and seven timed intervals. The order is shuffled within each round. The fixed launch labels give rows, key tile width, warps, stages and split count. The criterion for each query width is the sum of the three long-input medians. We also keep timings at 1,536 tokens to expose short-input regressions. Set `followup_dir` to a built `followup` profile for the [padded checks](tables/attention/follow_checks.csv). The first launch sweep stopped when Python released a CUDA graph during graph capture. We discarded that partial run, reset old graphs explicitly, moved collection outside capture and repeated the sweep.


The [contiguous prefill trial](dense_trial.py) feeds the same BF16 queries, keys and values to vLLM FlashAttention 2, FlashInfer and cuDNN. It measures attention after gathering and excludes the time to pack keys and values. Token-major and head-major variants receive the same values in their respective memory orders. The cuDNN arm requests bottom-right causal alignment on a grouped-query tensor. Before timing, compare the full output to vLLM on the original token-major input. Record a method as unavailable if it cannot run, returns a different shape or dtype, or exceeds 1% relative error in the output norm. Print any exception details on standard error only. Each timing row has nine CUDA event samples in shuffled order. Keep the initial version record and the measurements on stdout in `dense.check`.

### How many heads need a workspace at once?

The BF16 worker normally keeps room for 65,536 positions for each of four key and value heads on the GPU, with 256 channels per head. The same buffer serves all layers. [Group the heads](head_prefill.py) in pairs or singly, gather each group into a smaller buffer and apply the same causal FlashAttention 2 call to its corresponding query and output slices. Every query still sees the entire live key sequence. Only the order of work across independent groups changes. The space calculation for one head is 2 arrays × 65,536 tokens × 256 channels × 2 bytes = 64 MiB. Compare this allocation separately from peak memory on a server.

Run [head_trial.py](head_trial.py) from the probe directory with the `pool90` worker on the import path and no server running. Save stdout in `heads.check` and the digests of the trial script and worker manifest in `source.check`. Each of six shapes uses shuffled physical pages with a spare head between successive pages. In two shapes the device length is smaller than the host limit. Check every gathered entry against an independent gather, the fill beyond the live length, the two cumulative lengths, and exact output equality with all four heads together. Use two warm-ups per setting. In each of three groups of rounds, shuffle the methods once, then rotate twice so each occupies every position. The [results](tables/attention/head_prefill.csv) report the median of nine CUDA event intervals including the gather and the median percentage difference against the four-head call in the same round. They exclude the initial allocation and compilation. The benchmark itself keeps buffers for all three methods.

Repeat the [mixed terminal workload](mixed_commands.py) with `head2` and its own empty cache. The reference is the measured `pool90` worker. Both use the 0.90 memory fraction, BF16 storage, identical source order, queries, edits and priority settings. The new worker replaces only the temporary gather and attention path. Compare the replies byte for byte, the count of reused tokens on each command, the score and elapsed times. Inspect the sampled peak and minimum free device memory separately. Save the same receipts as for the 48-command reference.

The `head2` launch overlapped CI in every host sample. [Six temporary CPU limits](data/head2/quotas.csv) covered four worker processes at different times. The same two workers received 52 ms and later 30 ms per 100 ms. Two shorter jobs received 39 and 42 ms per 100 ms. The [two readiness waits](data/head2/host-waits.txt) sum to 120.068 seconds. Include both in the elapsed measurement. The limits were removed after the jobs or the timed work ended.

### Comparing two INT8 page layouts

[The write check](tables/attention/cache_writes.csv) uses the per-token, per-head vLLM writer for both storage layouts, including ignored slots. It compares every key, value and scale across a five-page cache after writes of 1, 9, 1,187 and 4,032 tokens, and checks a whole-page copy through the vLLM worker. We used both head-major and token-major input buffers with and without extra padding. Each logical page has 1,152 slots for each of four heads.

The read trial uses the BF16 fixture from the verification sweep, orders 576-token pages by the block table, pairs them and shuffles the pairs. It quantizes the same data twice. The usual layout puts a four-byte scale after each 256-byte key and value. [The other layout](cache_layout.py) keeps each head's keys, values and two sets of scales in four contiguous regions within the same page. The byte count is identical. We check that both layouts start with the same INT8 values and scales. A first attempt at the timing wrapper passed the original BF16 inputs with INT8 scales. It failed the numerical check on the first call. We corrected the wrapper, discarded that attempt and reran the trial.

[Read timings](tables/attention/cache_reads.csv) include the existing BF16 dispatcher and both 8-bit layouts. Select a launch by adding its three long-input median times at a given query width. We use the ordinary scale layout for the live INT8 server. Splitting into 32 segments was close to the fastest result at five through eight queries and faster than 64 segments on the short input. Three or four queries use 16 rows per tile. Five through nine use 32 rows. The long INT8 prefill gathers and converts one full layer into contiguous BF16 storage. Only the cache is quantized for this comparison. All servers already use AWQ weights.

Set `int8_dir` to the `int8` service directory for [byte_check.py](byte_check.py). This test uses the installed INT8 writer, randomized pages, padded BF16 queries and an output sentinel. The reference for each call is FlashAttention on those same quantized inputs explicitly multiplied by their scales and converted to BF16. This numerical check isolates the dispatch and data conversion from the effect of quantization itself.

### Do unused draft outputs matter during prefill?

Run `rows16` with the [paired driver](rows_trial.py) on a new worker, in the directory that contains `swift`. The earlier attention restriction already computes only the final sixteen outputs of an eligible MTP prefill. The new [private switch](last_rows.py) marks only those same calls. Within a single dense MTP layer, the output projection and feed-forward operations act on independent rows. We slice both operations after attention and restore the expected output shape. Queries, keys, values, cache indexing and the target network stay on their established paths.

The test requires one request and no more than eight draft slots. Late rejections can move the sampled row back by at most eight. The sampler consumes that row before the next decode call. The selection does not cover padded groups, longer speculation, additional MTP layers or applications returning all hidden states. Matrix multiplication can use different reductions on a smaller group. We compare suffix values before measuring speed.

The first file has 8,256 input tokens. In audit mode each eligible call computes both paths on its actual input, compares the final sixteen outputs and returns the full result. For the timed pairs, alternate which method reads a new 32K, 49K or 65K file first. Four different files per length give two observations of each order. Within a pair the prompts are identical and the cache namespaces are separate. Each open is followed by a question about another position in the same file. No text is omitted. Record `rows.trace` and the last six fields of each `MTP row test` line as `rows.check`, with one projection line followed by one feed-forward line for each eligible chunk. Replay [the checks](rows_stats.py) on the submitted inputs, accounting for every group and every pair. The audit is excluded from timing comparisons.

</details>

<details>
<summary>Preloading, final prefill refresh and repeated questions</summary>

### Start a chat before the question is ready

Use the [Focus Ready client](PRELOAD.md) from `--profile focus-ready`. The measured client differs from Focus Fast in the command processor, one Python module and the guide. The engine and settings have the same file hashes. The usual prime sequence must finish before the measurement. With the endpoint called `look`, run the [terminal driver](preload_trial.py) in the same directory as `ask9.py`. Set `RAKE_COOL_GAPS=1`. It uses the existing shared-host checks once per chat. Preserve `typing.jsonl` and copy the completed `gaps.log` to `client-gaps.txt`.

The trial alternates order in nine pairs. Each uses a new private cache namespace per command. Every 32K, 49K and 65K sample is tested with each pause of 0, 10 and 38 seconds. Start the clock just before Python launches. After the client reports that the prompt is ready, pause, send the ticket question, wait for the reply and send a second question. Both arms enable normal greedy verification and file priority. The preload arm adds `--preload`. If input arrives during the 150 ms grace period it skips the optional request. Otherwise the request asks the server to read the same attachment with a short fixed instruction and a one-token output limit. No preload turn enters chat history. Time from Enter includes any wait for the first request to finish.

The [replay](preload_stats.py) rebuilds the attachment digest and expected answers, checks the order and delays against the plan, validates nonoverlapping measurements, and extracts the client-reported time to first text from the command output. Time from launch adds the interval between process launch and writing the question to standard input. It excludes GPU cooling before a command. Do not add preload duration to either value. One observation at each size and delay measures the overlap possible on those files. The experiment uses synthetic delays and a loaded model.

For this launch also record the [file boundary lookups](data/focus-ready/states.check) and [released paths](data/focus-ready/paths.check). Each preload and each first question has a boundary lookup. Each follow-up uses the transcript and has no new attachment boundary. Match all three kinds of requests with the engine's release records. Preserve the two prime checks at the beginning of the timing log.

### Alternating questions and edits

We first ran the [mixed command driver](mixed_commands.py) on the same private endpoint as the preload schedule. The CPU guard stopped the service at 90°C as the client waited to submit command 38. We kept the [37 completed commands](data/focus-ready/cut/commands.jsonl), receipts, [pending hold](data/focus-ready/cut/hold.txt) and [stop message](data/focus-ready/cut/cause.txt). The GPU meter continued through shutdown. The last joint reading before shutdown recorded 49.28°C on the GPU and 86.375°C on the CPU. The earlier preload test was complete.

For the reported comparison, start a fresh `focus-ready` server and record it under `focus-mixed`. Check the [package digest](data/focus-mixed/manifest.txt) against [the first launch](data/focus-ready/manifest.txt). Run the standard two priming requests followed by the mixed driver. Use new namespaces and a fresh process per request. Set `RAKE_TRACE_PROPOSALS=1` before starting that server. The driver takes the server label and output path as positional arguments. Save `switch/commands.jsonl` and isolate the new entries for `states.check`, `paths.check`, `routes.check`, `fallback.check` and `client-gaps.txt` under `switch/`. Retain the initial two prime lines in the latter. Capture `switch/stage.gpu` for this interval separately.

At each size, two namespaces each carry eight alternating questions and edits. One begins with a question, one with an edit. Ask Qwen for the final positional parameter of a named function in the archive, or supply a separate function on standard input and request a single change. The twelve edit cases each appear at one length and in both orders. Ordinary questions use greedy decoding. Edits use thirteen source proposals with the same fallback as the other Focus Fast commands. Both use file priority. There is no preload, shared conversation history or prior answer in the new process.

Only the first request per namespace starts cold. Its paired command in the other namespace follows a command in the other mode. The remaining commands test whether returns keep using the file. The [offline replay](mixed_stats.py) recreates both the named function and expected edit, reconciles measured prefix hits and source proposals with engine records and scores answers without running generated code.

All 37 completed commands [matched the repeat](tables/project-switching/mixed_cut.csv) on input length, prefix reuse, returned text and finish reason. We exclude the shorter run from the totals. To compare cache capacity, use `pool90` for another fresh run. The only file change from `focus-ready` outside the manifest is the GPU memory fraction in `swift/launch.sh`. Keep the test order, prompts, namespaces, model and sampling parameters fixed.

To rerun the second layout, first finish the 48 commands. On that same worker use [rotation_trial.py](rotation_trial.py) with the label and `rotated/commands.jsonl`. Replace one copy by an archive with the second half of the component files moved before the first. The header, path of every component, and full source of every component stay intact. Choose four edits and four questions from the earlier 49K block. Verify that both layouts have the requested functions and the same references. Run this 16-command follow-up first on `pool90`, then on a newly started `focus-ready` worker recorded as `pool88` after its own 48-command run. Save the same per-command records and receipts, with the new interval of board readings. Both arms receive the same command order. The order of the memory settings is reversed.

The [server package](data/pool90/manifest.txt) is generated by `midrange/profile_builder.py --profile pool90`. The distribution command `python3 -SB scripts/export_long.py /path/to/pool90.zip --pool90` verifies this digest before replacing the two instruction files and updating their hashes. [Verification](../scripts/verify.py) checks runtime files against the measured package and the launcher's single changed line against Focus Ready.

### Refreshing a prefix at the last prefill step

Run the `laststep` worker from a fresh start after the usual two priming requests. Use the 48-command mixed schedule. This is the 0.88 worker with one additional condition tested. The ordinary file refresh runs when 1,024 or more prompt tokens remain to be processed. Let it run throughout prefill, including when only one to 1,023 tokens remain. Leave the separate rule for the previous request alone. A refresh may change the order of existing cache pages in the free queue. It cannot recover a discarded page.

For the `switch/final.check` receipt, start at command one and increment after each `Active file paths` record. For each `Final prefill refresh` line write the current command number followed by the last five integers (input length, remaining tokens, paths examined, pages moved, free pages). Rebuild all prefixes and answers in the usual way. Compare the timing and results of each command with the first 0.88 run. The extra log records add a small overhead.

Repeat the second layout trial on this worker immediately after all 48 commands, keeping the 48-command history in the server. Count the records from the start of this 16-command interval in `rotated/final.check`. Compare the results with the earlier 88% trial on the second layout. The [runtime manifest](data/laststep/manifest.txt) identifies the measured version. In the [distributed client](LASTSTEP.md), only the two instruction files and their corresponding checksums change. Verify that replacing the digest of `swift/rake_swift/active_files.py` in the original `focus-ready` manifest yields the recorded digest.

### Repeating two code questions

Two of the parameter answers differed within a pair. After the complete 48-command run, use [repeat_query.py](repeat_query.py) with the server name and `repeat/commands.jsonl`. Open the 32K Python archive in eight new cache namespaces. Within each pass use a plain question about `book`, an edit, a preloaded question about `book` and a plain question about `suffix` to open four distinct namespaces. Start the preloaded client one second before sending input. After each opening, ask both questions with and without `--no-text-cache`, one invocation per question. Reverse the order of openings and of the four probes on the second pass. Every probe uses seed 731 and temperature zero.

The server processes 42 requests across 40 commands. The two additional requests are the one-token preloads. Check all file receipts, both edit proposal logs, file hashes, prompt hashes, timings and order. Count opener answers separately. These two examples were selected after seeing disagreements, so their error rate cannot estimate the frequency of changed answers.

### Do warm and fresh reads agree?

Build the `recheck` profile in a fresh folder. Start the usual server with proposal counters and both priming requests. From the client directory run [recheck_trial.py](recheck_trial.py) once for each input size, in increasing order, without restarting the server. For example, the first invocation uses `python3 -SB ../probe/recheck_trial.py --size 32768 look n32768/commands.jsonl`. Use a new output directory per size. Record the same command and server receipts as in the mixed experiment, with the two primer rows followed by that size's 64 check intervals. For every `Prior chunk limit` entry, save the four trailing integers in `limits.check` in order.

For each archive, use the four earlier parameter questions. Parse the supplied Python with `ast`. Rank the remaining top-level functions with at least two ordinary positional parameters by SHA-256 of `recheck-SIZE/PATH/NAME`. Exclude earlier tasks and functions already chosen in a smaller band. Take the first eight. This gives 24 additional questions. The reference is the final ordinary positional parameter in each definition. No answer enters the selection rule.

Begin with twelve isolated cold reads per archive. Then open four separate namespaces, crossing two opening commands (an edit or a question with preload) with two reuse rules. Ask all twelve questions in each namespace in the same order, with a new client process and no transcript. Reverse the order of the two rules between openers and between successive sizes. Exclude the four opening commands from answer rates. Keep the two hidden single-token preloads in the engine audit. Each fresh answer serves as a reference for both openings. Count it once in the cold totals.

The [experimental hook](replay_tail.py) lowers the maximum length for a local cache lookup on marked questions. The prefill budget admits seven complete 576-token pages. Round the end of the shared file down to a multiple of 4,032 tokens and keep any tighter limit from the scheduler. The engine may miss this earlier checkpoint. Check the observed hit against the receipt and include any misses in the results. This bound leaves the full text, question and verification rule unchanged. It does not force the same arithmetic as an independent read.

Compare [answer agreement](tables/project-switching/recheck_pairs.csv) with a fresh read on exact text and finish reason. Separately count [correct answers](tables/project-switching/recheck_summary.csv) against the parsed source. Preserve the split between earlier and new tasks. The two observations for one question share a prompt and a fresh reference.

</details>

<details>
<summary>Python declarations and questions about function bodies</summary>

### Repeating every module-level function declaration

On a fresh 90% server, run [index_trial.py](index_trial.py) from the packaged client with `python3 -SB ../probe/index_trial.py look listing/commands.jsonl`. Record the usual priming and command receipts and cooling intervals. [pack_context.py](pack_context.py) constructs each attachment. The original matches the archive byte for byte. The other two add one block immediately after the header or at the very end. The block contains each path with module-level Python functions and every such declaration in file order. It includes async functions, annotations, defaults and multiline signatures through the colon. We use the original code to score responses. The block is independent of the question.

Within each size, alternate the previous twelve parameter questions with twelve further questions on different functions. The union of unused eligible pairs of file and function across the snapshots contains exactly 36 members. Give priority to functions absent from all larger snapshots and break ties by SHA-256 of `index-SIZE/PATH/NAME`. Select twelve unused pairs at each size in ascending order of archive length. The additional set tests other definitions in the same project. We selected the question type after observing the errors in the fresh-read comparison.

At 32K run plain, front, end. Rotate that order one place to the left at each larger size. For each layout open the file with a neutral request for OK, then run the 24 questions without history. This gives 225 separate client processes and nine cache namespaces. Include the nine opening times in total elapsed command time and exclude their replies from the answer counts. Check the [paired answers](tables/project-layout/declaration_pairs.csv), [lengths and times](tables/project-layout/declaration_summary.csv) and the complete [receipts](tables/project-layout/declaration_commands.csv). Preserve the split between previous and additional questions.

#### Questions whose answers are in the function body

We added this control after seeing the improvements on 32K and 49K parameter names. Use the same loaded server with six new cache namespaces. Run `python3 -SB ../probe/body_trial.py look body/commands.jsonl` after the 225 previous commands. Retain the two priming intervals plus the new command intervals. Capture the same four sets of worker counters for just this stage.

The [driver](body_trial.py) visits the same 72 functions and asks for the first call name inside the body. We retain all 70 with a call. Consider only `ast.Call` nodes under statements of the function body. Order by the line and byte column at the end of the callee expression. This takes the first call-opening parenthesis in source order for the ordinary calls here, including calls such as `f(g())` and `f().g()` where the reference is `f`. Take just the final attribute or identifier. The function signature alone does not specify this answer. The same name may also occur elsewhere in the project or in the list.

Compare the two unchanged attachments, plain and index at end. Run end first at 32K, plain first at 49K and end first at 65K. Each layout starts with the same request for OK. Include its command time and score only the following questions, with 22, 24 and 24 at the three sizes. [Individual responses](tables/project-layout/body_commands.csv) · [Paired comparisons](tables/project-layout/body_pairs.csv) · [Gains and losses](tables/project-layout/body_summary.csv)

#### Varying the question and repeating the named function

After the first 32K run produced many overlong answers we designed a [follow-up](locate_trial.py) with the original wording, a shorter question and the shorter question after a verbatim copy of the named function. Keep the complete unindexed project in every prompt. Use a new namespace per size with one neutral opening. For every function run all three prompts, cycling the order by function and shifting the starting point between sizes. The shorter question still asks for the first call in source order and just the name. The excerpt is obtained with `ast.get_source_segment` from the path and function supplied in the question. It includes the definition through the end of its body and omits preceding decorators. We do not select any lines using the answer.

Run `python3 -SB ../probe/locate_trial.py look locate/commands.jsonl` on the same server after the preceding 371 commands. Keep the initial two priming checks plus this stage's 213 checks. Preserve the per-command path and checkpoint counters. Count all 70 responses per wording, including those that reached the 24-token limit. Compare [time, output length and exact answers](tables/project-layout/locate_summary.csv). Report the three shared opening times separately. Only one request per function includes its excerpt. The timer begins after preparing each prompt, so parsing the source to obtain an excerpt is separate from the client command.

#### Attachment preparation

Time the standalone script separately on the serving host with `timeout 90s python3 -SB ../probe/pack_trial.py packing.jsonl`. The [driver](pack_trial.py) writes out the snapshot files first. It then times five rotations of five commands per size, each with a new Python interpreter and its output redirected to a regular file. We apply the deadline to the whole trial to avoid the timed polling loop in Python 3.12 when waiting on a single process. Compare the original order, the three files moved to the end, a front index, an end index and the combination of moved files and an end index. Each output must match the expected bytes for the standalone header. These timings include local I/O and exclude server work and network transfer. We ran these 75 commands after the 88% two-chat driver had finished. The serving process was still loaded but handled no requests during packing. One build job was still subject to its temporary CPU allowance. Hardware waits between model calls are separate. The [recorded times](tables/project-layout/pack_times.csv) report five observations per size and method.

</details>

<details>
<summary>Chat histories, template markers and late switches</summary>

### Keeping both histories

Use the [two-terminal driver](growing_trial.py) on two fresh servers with the same packages as in the mixed run. Run the 90% trial first. Feed each client a different 65K release log. Set `--chat --keep-file --drafts 4 --seed 731 --temperature 0 --max-tokens 896` and save the same attachment and timing receipts. Each opening asks for a ticket. Follow the existing eight writing tasks per file and ask for a different ticket after each. Keep both processes open and never reset either. Only one request is in flight. Compare 34 turns per worker. An individual prompt can grow beyond 65,536 tokens, where we would usually start the next experiment with a fresh log.

Rebuild the history fingerprint from the exact prompts and replies in each chat, including whitespace. The [analysis](growing_stats.py) checks the two opening file lookups and the file priority records on eligible turns. The priority rule in this package stops at 68,608 input tokens. Count the history matches and output matches separately. If one response changes, later questions can have different histories. Report total turn time including any prefix misses, the time between turns and correct ticket lookups separately. We sum time to first text on identical histories. For comparable completion times we require the same history, reply text, stop reason and output token count. Identical histories include the same rendering of previous visible replies. This matched subset can omit the very turns when a cache change affects the output. No reference is available for the writing tasks.

After the two original launches, repeat the complete sequence on the [88% worker with the extra refresh](data/roomstep/manifest.txt). The runner records `growing/final.check` with the same six fields as for the mixed trial. The first column counts eligible commands because `Active file paths` is printed only when the file rule runs. Pair these rows with the subsequence of eligible inputs. The [matching script](growing_stats.py) verifies the original and edited worker against the same schedule.

#### Keeping the priority rule active past 68,608 tokens

In the 90% test the first complete miss after opening the files occurred at 68,909 tokens. We chose a second run on another fresh 90% worker. In [follow90](data/follow90/manifest.txt) the only change in the worker is the upper bound in `active_files.wanted`. A request with `--keep-file` can refresh an existing attachment through 73,728 tokens, enough for eight replies of at most 896 tokens plus the questions and short ticket answers in this test. We keep the previous lower bound, the 1,024-token condition during prefill and all the rules for opening an attachment. The single-request limit and memory allocation stay the same. The test uses [the same two logs and all 34 prompts](growing_trial.py). Retain the same receipts and compare [matched histories and replies](tables/growing-chats/extended_pairs.csv) separately from [elapsed times](tables/growing-chats/extended_summary.csv). This is a follow-up selected from the first run.

#### Can each conversation resume closer to its latest question?

In `room90`, turn 27 reused 65,280 of 69,103 input tokens, taking 2,723 ms to begin the reply. To test whether an existing more recent checkpoint helps, compare `turn90` with `follow90` using the same 34 turns. The service settings, memory fraction and 73,728-token ceiling match. The [client and worker change](profile_builder.py) uses `rake_turn_tail=1` only after a chat with `--keep-file` has history. The opening still requests the original file boundary. On subsequent turns the worker searches near the last 64-token boundary strictly before the end of the input. It searches at most 18 positions, each 64 tokens apart. A successful lookup uses a matching attention page and all three recurrent states. The normal promotion operation still checks the path. This changes priority only. The worker holds no local copy of the model state, and vLLM checks the actual prefix on every return.

Check the requested point, actual point, number of surviving paths and inactive blocks moved on every eligible turn with [the same replay](growing_stats.py). A lost original file checkpoint could make a reset or a different question on the original file slower. These sessions never reset and do not test that tradeoff. The [command log](tables/growing-chats/latest_commands.csv), [paired turns](tables/growing-chats/latest_pairs.csv) and [summary](tables/growing-chats/latest_summary.csv) keep these timings distinct from the original memory comparison.

#### Does the prompt end survive the next request?

Turn 33 on `turn90` produced a full miss despite two active paths at the end of turn 32. We replayed the tokenizer on the still-running server, after the timed suite, using `growing_tokens.py`. Check [the measurements](tables/growing-chats/marker_tokens.csv) against the [per-turn log](data/turn90/growing/tokens.jsonl). For all three original 90% runs, reconstruct the original messages including the document in the opening user turn, append the visible answers in order, request the chat template with thinking disabled, and verify the length against the reported input count. The first audit of `room90` stopped after 31 of 32 comparisons. We repeated the entire token audit for that log. On `prior90`, use the same procedure with that worker before stopping the server. The extra tokenizer requests do not contribute to the client or GPU timing for the 34 prompts.

```sh
python3 -SB ../probe/growing_tokens.py demo growing/commands.jsonl >growing/tokens.jsonl
```

For every return, compare the resulting sequence to the previous request on that terminal. Save the digest of each full sequence, the common length and IDs at the first difference. Confirm the lengths, suffixes and digest chain in [growing_stats.py](growing_stats.py). The receipts retain a short part of each side. The rest of the comparison requires the tokenizer. The saved history uses the original assistant text, including whitespace, without a thinking marker.

On turn 28 the worker selected 69,952 tokens. Log B's next request shared 69,950. Its final four tokens before generation were 248068, 271, 248069, 271 in the earlier prompt. For [the follow-up](data/prior90/manifest.txt) require that exact suffix on a later message. Start the backward search at the 64-token boundary at or before the suffix. With an absent or unknown suffix skip the new selection. Keep the opening question, search length, 73,728-token priority cutoff, memory allocation, proposal schedule and normal verification unchanged. We picked this change after examining the miss. Rerun all 34 turns with live answers on a fresh server. The [installation guide](PRIOR90.md) explains the remaining limits.

#### Replaying a fixed conversation

Two inputs in the longer-interval test reused 65,280 more tokens than the corresponding requests at 90% with the original cutoff. Both generated different writing. To compare the same questions and histories on all turns, take the first [90% recording](data/room90/growing/commands.jsonl) as the conversation. Run three fresh servers in reverse order. Use `turn90` for `fixedturn`, `follow90` for `fixedfile`, then `pool90` for `fixedbase`. Use the same memory and generation settings throughout. The baseline repeat also checks how well the replay reproduces the original session.

Place the recorded file at `../room90/growing/commands.jsonl` relative to the worker directory. Put [replay_chats.py](replay_chats.py) in the shared probe folder beside [growing_trial.py](growing_trial.py). Use the preceding 34-turn protocol, substituting the following driver call after warmup.

```sh
python3 -SB ../probe/checked_trial.py holds.log ../probe/replay_chats.py demo >growing/commands.jsonl
```

The launcher prepares two terminals and reads the saved responses before the first prompt. Each request streams the model's actual answer. At the point where the terminal commits history, it inserts the recorded answer for the next request. This leaves all generated tokens in the timing and keeps the visible chat history fixed. The server's cache still reflects its actual execution. A session that generated a different reply can therefore have different cached pages. The replay measures the same input sequence, with ordinary verification and no constraint on generation.

In these three raw logs only, `reply` is the committed text and `actual_reply` is the model output. The [validator](growing_stats.py) requires the reference digest, document, prompt, history hash, input count and committed text to match on every turn. It copies only the generated reply into [the analysis table](tables/growing-chats/fixed_commands.csv) and grades that text. Compare the [two return times, all answers and matching counts](tables/growing-chats/fixed_summary.csv) and [individual requests](tables/growing-chats/fixed_pairs.csv). Writing quality and any benefit after a further switch are outside this comparison.

#### Two new logs with controlled alignments

This is a deliberate stress test. We selected the seeds 743121 and 743122, offsets and question order after diagnosing turn 33 and before issuing questions on either new file. Run the [same package as turn90](data/alignend/manifest.txt) and the [same package as prior90](data/alignsafe/manifest.txt) on separate fresh launches. Only the selection rule changes. Each runner alternates between two logs, one request at a time. The two opens each use a new 65K log. The next two prompts include 106 extra unlabelled records followed by a series of `ok` flags and a ticket request. The remaining 16 prompts each contain flags and a ticket request. All commands allow 24 generated tokens.

For each log, the requested input lengths at the eight measured boundaries are 68,800 plus 192 times the zero-based index plus an offset. Use offsets 0, 1, 4, 2, 5, 3, 63 and 32 on A, and 3, 5, 2, 32, 1, 4, 0 and 63 on B. End each series with one more question so the last offset also has a successor. Alignments apply to the **previous question on the same log**. Every observation has exactly one intervening turn in the other terminal. Remainders 1, 2 and 3 can place the last complete 64-token boundary inside the marker. The other five are controls.

Before measurement, we used the tokenizer on `prior90` to fit the number of flags assuming the expected ticket reply on each turn. Count the first flag when estimating length, since two adjacent periods can merge when no flag is present. This checks input length without neural generation. Use the same [frozen lengths](alignment.json) on both servers. Timed questions use actual answers. Keep any departure from the requested offsets and report it in the table.

```sh
python3 -SB ../probe/alignment_trial.py demo --fit >fit.json
cmp fit.json ../probe/alignment.json
mkdir alignment
python3 -SB ../probe/checked_trial.py holds.log ../probe/alignment_trial.py demo >alignment/commands.jsonl
python3 -SB ../probe/growing_tokens.py demo alignment/commands.jsonl >alignment/tokens.jsonl
```

Retain the same path, opening, empty proposal and fallback files, and command checks as for `growing/`. Keep `chat.gpu` and an identical `alignment/stage.gpu` for the timed driver only. Compare the [actual input digests](tables/chat-alignment/alignment_pairs.csv), [boundaries](tables/chat-alignment/alignment_tokens.csv) and [summary](tables/chat-alignment/alignment_summary.csv). The synthetic lengths cannot estimate the incidence of this alignment in real sessions.

For the two initial alignment launches, the recent-prompt run had [two job limits of 56 ms and a shorter one of 43 ms](data/alignend/quotas.csv) per 100 ms. The earlier-checkpoint run had [two at 57 ms](data/alignsafe/quotas.csv). These limits were released on job or server exit. Host load and deliberate cooling varied. The recorder on the latter started 2.654 seconds before the first client check. A test comparing only the two durations rejected that run. For these new logs and the six additional switches we compare each command's wall and monotonic clocks, check the sample coverage of both ends of the actual request window and retain all raw samples, including any lead time before the first check. The [board table](tables/hardware/session_power.csv) gives the two durations separately. No client timings were changed.

#### Does the key look one token further?

The original test grouped offsets 1–3 as inside the marker. While inspecting the first launch we saw an older hit on return 9 despite a selected state at the end of the matching tokens. In the installed vLLM 0.36.0 code, `MTPSpeculatorConfig` inherits `uses_target_hidden_states` and `draft_kv_depends_on_lookahead` from `EagleSpeculatorConfig`. `SpeculatorConfig.num_hash_lookahead_tokens` resolves to one. Each cache key includes the following token. We therefore report offsets 1–3, 4, and the remaining controls separately in an exploratory comparison. Keep the original grouping above intact.

Run the identical 20 prompts and token audit on `alignkey` then `alignwrite`. These workers use the mounted block pool’s actual lookahead on later messages. They skip the hint if it differs from one or the last four token IDs differ from the expected marker. For each later prompt of length *n*, try a checkpoint at or before the largest multiple of 64 no greater than *n* − 5. Keep a receipt of the prompt length, lookahead and requested position from each `Turn hash lookahead` line in `alignment/lookahead.check`.

The [optional write hint](turn_hint.py) also asks the scheduler for an aligned checkpoint at that position when the original prompt length modulo 64 is 1–4. It uses the existing shared-prefix and partial-attention mechanisms. It leaves an existing suffix hint or scheduler junction alone. Log the input length, prior hit and position from `Turn checkpoint requested` lines as `alignment/requested.check`. The request is advisory. Compare it with the state found on release and the amount reused on the next turn. A valid key can still be lost under memory pressure. The hit lengths are always vLLM's own.

The [lookahead check](data/alignkey/quotas.csv) overlapped two limits of 62 ms per 100 ms. [Writing a state](data/alignwrite/quotas.csv) overlapped two at 37 ms. Both launches began with two active jobs. A fourth worker briefly overlapped the write trial. Limits ended with the job or the server. The separate host-load table records every sample with at least one running CI job.

#### Switching again after turn 34

After observing just one path at the end of `prior90`, we specified [six new returns](return_trial.py). Start an empty worker with [the same code](data/return90/manifest.txt). Run the full 34-turn growing chat, followed without a reset by three questions on each log in the order amber, rowan and harbour. Switch terminals on every new question, starting with A. None of these ticket names occurred in the earlier questions. Keep all real replies in history, the same 896-token cap and the same order up to turn 34. The program runs all 40 commands in one invocation.

```sh
mkdir returning
python3 -SB ../probe/checked_trial.py holds.log ../probe/return_trial.py demo >returning/commands.jsonl
python3 -SB ../probe/growing_tokens.py demo returning/commands.jsonl >returning/tokens.jsonl
```

Keep the same path, timing and GPU receipts as for growing chats. Do the token audit after timing ends. For each run compare the first 34 prompts, answers and reuse counts against `prior90` before scoring the next six requests. Report every full reload, count tickets by exact match, record first-text and completion times and separate the two initial reads. This schedule deliberately pushes both histories past 70K. It probes a possible failure at the end of one specific conversation.

For the memory comparison, repeat those same 40 requests with `return91` from an empty cache. This worker makes two changes to `prior90`. It uses the temporary two-head buffer and sets the memory fraction to 0.91. The goal is to redirect about 120 MiB to persistent cache while holding measured peak memory near the baseline. Retain the same marker rule and the same BF16 storage. The [48-command control](#how-many-heads-need-a-workspace-at-once) tests the buffer alone on a separate workload. Compare both input histories before attributing a later wait to a different state.

The [original 40-turn launch](data/return90/quotas.csv) overlapped three temporary limits of 32.5 ms per 100 ms. The [two-head launch](data/return91/quotas.csv) overlapped two at 49 ms. The original run paused once for 7.00 seconds for other work. These limits applied to specific jobs only and ended with the relevant job or server.

Finally, repeat the 40 turns on `turn91`. This combines the 0.91 worker and the earlier `alignwrite` changes. Keep `returning/lookahead.check` and `returning/requested.check` as in the alignment trial. For each eligible turn confirm that the requested state is after the live hit and at the target implied by the prompt tokens. For both new workers compare digests from the tokenizer with those of `return90`. Also compare `turn91` directly with `return91` to separate the effect of the request for a checkpoint from the change in memory. The write and the extra token in the lookup key change together in that last comparison.

The [combined launch](data/turn91/quotas.csv) overlapped two limits of 49 ms and one shorter limit of 41 ms per 100 ms. A [10.006 second pause](data/turn91/host-waits.txt) preceded turn 20. The [session power table](tables/hardware/session_power.csv) includes this interval. The [client summaries](tables/growing-chats/return_summary.csv) keep the readiness checks separate.

</details>

<details>
<summary>Installed clients, file order and the draft vocabulary</summary>

### Checking the installed clients

Use the [Last Step](LASTSTEP.md) and [Return 91](RETURN91.md) packages one at a time on the prepared host. Verify each manifest from its own directory with `sha256sum --quiet -c SHA256SUMS`. Run `python3 -ISB temperatures.py --csv --serve demo` in a login session. In another terminal in the same directory run `python3 -SB status9.py demo --wait --memory`. We used the labels `step65` and `main65` in the [transcripts](data/installed). The example uses `demo` for either server. Start with a fresh server each time.

For Last Step, ask the same question from two isolated cache groups. Each command opens its own client. The first two [reads](data/installed/stepswitch.txt) took 32,723 and 32,768 ms. The returns took 87 and 79 ms. This isolates the prefixes of two copies of one file. The earlier 40-turn comparison used two different logs.

```sh
question='In rtx3060/qwen35/warm/messages.py, what is the default value of the timeout argument to the request function? Return only the integer.'
for group in sampleLeft sampleRight sampleLeft sampleRight
do
    printf '%s\n' "$question" | python3 -SB ask9.py demo --context samples/project-65536.txt \
        --keep-file --gaps --temperature 0 --seed 731 --max-tokens 24 --cache-group "$group"
done
```

For Return 91, keep the messages in a [single conversation](data/installed/main65-chat.txt). All three replies must equal `120`.

```sh
question='In rtx3060/qwen35/warm/messages.py, what is the default value of the timeout argument to the request function? Return only the integer.'
printf '%s\n' "$question" 'What was that timeout again? Reply with digits only.' \
    'Check the default request timeout in that same Python file one more time. Reply with digits only.' |
    python3 -SB ask9.py demo --context samples/project-65536.txt --chat --keep-file \
        --gaps --temperature 0 --seed 731 --max-tokens 24 --drafts 4
```

On each server, follow the questions above with these checks. The essay is a timing sample. Check all five tickets against the generated log and compare the function with the expected edit after removing any outer Markdown fence. The last command gives the reader a one-second head start in a fresh cache group. It discards one generated token. Time to first text starts when the question arrives.

```sh
printf '%s\n' 'Write a short essay about cheese' | python3 -SB ask9.py demo --gaps
python3 -SB try_file.py demo --size 65536
python3 -SB try_edit.py demo --size 65536 --drafts 13
(sleep 1; printf '%s\n' "$question") |
    python3 -SB ask9.py demo --context samples/project-65536.txt --chat --keep-file \
        --preload --cache-group checkpreload --temperature 0 --seed 731 --max-tokens 24 --gaps
bash stop.sh demo
```

Two background jobs had temporary CPU allowances of 44 ms each per 100 ms during the Last Step check. During the first Return 91 launch two had 47 ms each. A third job started and the CPU guard [stopped the launch at 86.75°C](data/installed/cutoff.txt). The guard checks the host more often than the [GPU sampling loop](data/installed/temperatures.csv). That explains why the last periodic CPU sample before the stop was 75.875°C. On retry two allowances were 33 ms each and a third was 42 ms during part of the run. The CPU cutoff stayed at 84°C. Peak sampled GPU temperatures on the completed runs were 72.75°C and 72.22°C. These checks document a working installation under changing host load. They cannot establish a small speed difference between the packages.

We restored the temporary CPU limits after each run. Python reported cleaning up one semaphore on both normal shutdowns. We found no remaining named semaphore for the serving user, private endpoint file or GPU compute process.

### Changing file order before editing

Start the 90% server from the identical [measured package](data/arrange/manifest.txt), with the same trace settings and two priming requests. Run [arrange_trial.py](arrange_trial.py) with the server label and `order/commands.jsonl`. Use the same receipts as in the mixed test, leaving the source proposal receipts empty. The script takes the frozen sources from `source.json` beside the driver on the test machine. On the laptop it can reconstruct them from the repository. [Replay](arrange_stats.py) always reads the repository files and verifies the digest of every attachment and prompt.

For each of three existing archives, compare the original file order with a fixed order that moves the three files from [source_trials.py](source_trials.py) to the end. Keep all other paths in their original order. In that final group put `stride/analyse.py`, `warm/messages.py` and `warm/track.py` in that order. This uses decreasing byte size before any edits. The two layouts use the same headers, paths, contents and questions. We expect these three files to change. We also edit two files outside that group, `warm/interactive.py` and `warm/run.py`. These are the other two files common to all three layouts in which we found top-level functions with integer positional defaults of at least ten.

For each function ask for the default value of one argument. Change that value to a different integer with the same digit count, ask again, restore and repeat. Use a new process for every question, with the same cache namespace for all fifteen commands of one layout and size. Run the original layout first in the smallest and largest bands and second in the middle band. Keep the order of edits fixed. Use normal verification, temperature zero, seed 731 and a limit of 24 output tokens. Do not include the output of earlier questions in subsequent prompts.

The CLI timer includes interpreter startup and reading the file. The first-text timer starts inside the client. We report time for the checks and for writing each snapshot separately from command time. Constructing the snapshots in memory and starting the server are outside the comparison. The script checks a preselected edit list and does not estimate how often a user can identify it. Count a wrong or missing answer even if only one layout produced it.

### Can an index help after moving the files?

In the 65K moved layout the answer to one question was incorrect both before and after an edit. We chose to test an additional index after seeing those two errors. Start a separate `pool90` worker and repeat the 90-command schedule with `arrange_trial.py --joined`. Keep the marked files at the end in both arms. In one arm also append the list from `--python-index end`, rebuilding it before every change or undo. All source files still appear in full and in exactly the same order. Record the same command files, clocks and receipts under `data/joined/`. Both arms get a new cache namespace per size. Run the index first at 32K and 65K, and second at 49K.

The [analysis](arrange_stats.py) verifies the input files and compares the answers, time and reuse [within this launch](tables/project-layout/joined_pairs.csv). An additional [repeat check](tables/project-layout/joined_repeat.csv) compares each of the 45 unindexed commands with its counterpart in the earlier moved layout. A disagreement with its own control would limit what we could infer about the index. The experiment reuses all five earlier functions. The answer to each of these questions occurs in the declaration. The command clock excludes packing and the guard before each request.

### Changing just the neural draft vocabulary

Use `output8` with the same `confirm` and `practice` command order, fixture hashes and temperature settings as `edge8`. Run `input_trial.py --with-cache confirm` and then `function_check.py` on the same server. Preserve the same profile, quantization and output verification method. The [builder](output_rows.py) checks the digest of the HyperQwen list, keeps 40,944 valid ordinary IDs, then adds the first sixteen missing English IDs. The draft model scores the same number of rows in both conditions. The ordinary target, including its approximate Sprint scoring, is unchanged. The replay separates lookups, prose, code-like writing and Python edits. Count differences in completions and volume alongside timing and matched work. See [credits and terms](SOURCES.md).

</details>

<details>
<summary>Shared prefixes, page copying and randomized pairs</summary>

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

The script warms each path twice and randomly orders the two calls within each of 15 trials per layout. Wall time includes the host planner, transfer of the run list, kernel and final device synchronization. A second test reorders the input views ahead of time so both paths see dense suffixes. [Copy pairs](tables/page-copy/copy_pairs.csv) match prompt digest, case, temperature, seed, output allowance, draft count and expected answer across servers. [Summary groups](tables/page-copy/copy_summary.csv) split identical-reuse hits with at most 128 new tokens by divisibility of the reused length by the physical page size. Other groups contain zero hits, longer suffixes and different reuse counts. These are observable request classes. Only the isolated trial counts kernel programs directly.

## Randomized request pairs

Build the two private experiment profiles `within` (BF16) and `within8` (INT8) on the inference host. Run the standard capture for each on a fresh worker. Omit `--validation`. Each service creates its own 40-byte file called `.copy-test.bin` in the service directory. Only the experiment builds contain [the switch](copy_toggle.py). A single client changes its first word **between** requests. The worker counts views, emitted runs, payload and views handled by the ordered planner. The switch runs in both conditions. The published clients contain neither the switch nor the counters.

For each band [within.py](within.py) makes one log with two lengths. Both prompts ask for the same ticket. The second inserts 64 filler tokens before the question. The shorter prompt ends 32 tokens past a multiple of 1,152. With an exact repeat, a match on the 64-token grid should leave 32 new tokens in either case. It should end on a whole page for the shorter prompt and inside a page for the longer one. The service reports the actual reuse. Both calls enable text reuse. Neither supplies a suffix hint.

We first warm both lengths and both paths. Each length then gets 12 pairs of consecutive requests per band, with each routine first six times and the order randomized. We also randomize which length goes first in each round. This gives 72 timed pairs per service. The trace retains the four warmups per band with trial number −1. This tests latency while repeating the same requests. The trials measure timing variation on six prompts per service. They do not sample 72 independent tasks. [Pairs](tables/page-copy/within_pairs.csv) · [Summaries](tables/page-copy/within.csv)

### Repeating an exact transcription

In the draft-count sweep, the first request to copy the passage can have a different length of cache hit from a later request. To isolate proposal count, the `within` driver also writes `recopy.trace`. After each file's planner trials, it fixes the planner to memory order, appends the existing transcription instruction and passage, and uses the same namespace. Both four and seven drafts get one warmup. We time six pairs of identical greedy requests per size, assigning each proposal count to the first slot three times in a seeded random order. [The table](tables/overview/recopy.csv) reports exact passage matches, equal reuse, first text and end-to-end time separately. All sizes ask for the same passage. This measures the cost of repeating a fixed output.

</details>

<details>
<summary>Recurrent state eviction and checkpoint placement</summary>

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

On the next server we ran `project_trial.py NAME FILE --anchors` with two paths first, then earlier states and then one path. The first two arms completed all nine visits each. We [held the final control](data/anchors/interleaved.txt) when builds arrived. We stopped the client and server before the temperature cutoff. The [combined record](data/anchors/session.csv) peaked at 88.75°C on the CPU. The [one-second CPU log](data/anchors/interval.csv) subsequently reached 96.50°C on the chiplet sensor at 05:13:20, with three workers active. The cooling control value at the same instant was 91.50°C. The two sensors report [different measurements](https://docs.kernel.org/hwmon/k10temp.html). Our [26 completed requests](data/anchors/interleaved.trace) and [worker record](data/anchors/interleaved.check) remain separate. [First comparison](tables/file-rotation/interleaved.csv) uses the two complete arms only. To repeat the three conditions in reverse order on a new identical worker, use `--profile isolated --validation`. This also isolates the priority list as described below.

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

We also reconstruct the final priority decisions before each edit. Each file has two intervening visits in the ABC cycle. In the second of those visits, its path is the older one. [Coverage](tables/file-rotation/coverage.csv) reports available, selected and actually reused positions on that path. The approximate location of the first changed line omits the chat template. It is used only in the analysis.

### Refreshing checkpoints during prefill

In the first rotation of the placement experiment, the largest file originally had 114 pages. By the time it first appeared in the list of completed paths, the earliest remaining candidate was on page 84. We designed a separate test of whether a checkpoint can be kept earlier, while the file is still being processed. This is a follow-up prompted by that observation.

Build `--profile during` and use the same trace options as the isolated worker. Use [capture.py](capture.py) with this profile and `--block 0` or `--block 1` on separate fresh servers. Each block has two sequences of nine visits to new logs, with Spread first in block 0 and second in block 1. The alternative also gives priority to up to four materialized checkpoints in the active file. It starts refreshing the previous file when just one has completed. [The worker](active_states.py) uses spare blocks after reserving space for the completed paths. It touches only existing states through the same reference-counted operation as Spread. Its selection has no access to any upcoming request. This changes which states receive priority and when. The attention and recurrent pools have the same capacity.

We fixed edits at one quarter, one half and three quarters of the eligible lines, in that order in the first block. In the second block we used three quarters, one quarter and one half. The 65K file comes last in both blocks. Use the same extraction as above for `keep0.check` and `keep0.placements`, or use `keep1` in the second block. For `keep0.live` or `keep1.live`, preserve the order of both the `saved` lines from the priority trace and the fields after `During prefill`. Save the output of `sha256sum SHA256SUMS` as `manifest.txt`. The replay checks that the baseline had no active promotions, that the new decisions used only positions already reached, and that each choice matches the CPU solution of the spacing problem.

</details>

<details>
<summary>Source proposals, fallback, wider drafts and complete edit sessions</summary>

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

The [replay](tables/attention/wide_queries.csv) compares four sequence lengths and four query counts. For each pair it records the installed BF16 kernel and 36 alternatives, with two layouts, six tile configurations and three partition counts. It reuses the same random cache after packing one INT8 copy. Compare the maximum relative difference and the median time for each shape. At fourteen queries, the 32-by-32 INT8 tile with four warps, two stages and 32 partitions took 1.131 ms at 65K. The 64-by-32 choice took 1.559 ms. The `byte13` worker uses the first configuration on its eligible 10–14-query path. This timing covers just one attention operation.

Use `span_trial.py` on `span8`, `--backoff` on `backoff8` and `--thirteen` on `byte13`, each on a fresh INT8 worker with the same full archive schedule and route receipts as the corresponding BF16 launch. These workers use 1,152-token pages. They do not run the two-path BF16 eviction rule. The example in [draft_changes.csv](tables/source-drafts/draft_changes.csv) holds input, placement and instruction fixed. The matched subset also requires the same reused prefix length, exact reply, output length and finish reason. Cross-worker comparisons can also reflect host load and the different page geometries.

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

</details>

<details>
<summary>Completion prefixes, punctuation and generated tokens</summary>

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

</details>

<details>
<summary>Alternating files and conversations in the terminal</summary>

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

</details>
