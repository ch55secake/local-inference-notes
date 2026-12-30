# Replaying the draft length comparison

## Offline

Keep the sibling `warm` and `stride` directories together. From `stride`, use Python 3.11 or newer and Bash on a Unix-like system. The captured data covers 1,350 replies across 33 runs. This count includes preparation requests, paired repeats and CLI calls. It is not a count of independent prompts. These commands use only the standard library, generate local tables and rebuild the offline page.

```bash
python3 -SB -m unittest test_stride
python3 -SB frontier.py
python3 -SB audit.py
python3 -SB baseline.py
python3 -SB startup_read.py
python3 -SB lengths.py
python3 -SB concurrent_chat.py
python3 -SB client_check.py
python3 -SB position_report.py
python3 -SB analyse.py
python3 -SB combined.py
python3 -SB viewer.py
```

[The protocol](protocol.json) gives each run's prompt set, starting draft order and greedy flag. A fourth field, if present, is the number of repeats. A fifth overrides the token limit. A zero in the order selects the server default. [The audit](audit.py) reconstructs the requests and checks the recorded answers, order, seed, temperature, token counts by draft position and visible chunk times. The acceptance counters come from the dedicated server's vLLM metrics before and after each request. Prompt text, model output and timings are in the JSONL files in [data](data/). Model replies may be false or incomplete.

`python3 -SB bundle.py` packages a fixed set of files, runs the offline procedure in a clean extraction and compares regenerated results byte for byte. The bundle includes GPU readings and excludes compiler caches, private endpoints, virtual environments and model weights. See [sources and permissions](../warm/SOURCES.md) and the [model revisions](../warm/models.json).

## Fresh runs on the same host

The two server launches are separate experiments. The server launcher is specific to Rake's Linux systemd layout, NVIDIA GPU, storage device and existing Qwen environment. It creates a private scope with no swap. When at least 8 GiB is available, the soft and hard memory limits are 5,500 and 6,500 MiB. With 7–8 GiB available the limits are 5,000 and 5,750 MiB. The first launch used the higher pair and the second used the lower pair. The scope uses idle disk priority, a 24 MB/s read limit, 225 read operations per second, a 2 MB/s write limit, 275% CPU quota and a low CPU weight. Running with these limits can raise cold startup time substantially. Inspect [start.sh](start.sh) before using it elsewhere. It uses noninteractive sudo to set up the scope, then drops to the original user to launch the server. The vLLM cache and weights come from the existing installation.

Use a fresh directory on a memory filesystem that permits execution. The example expects the existing installation in `$HOME/qwen35`. Set `base` to the actual location before running. The copy keeps the modified scripts and temporary endpoint separate from the installed client. Use a dedicated, otherwise idle GPU. Run only a single client against this endpoint.

```bash
set -e
umask 077
base="$HOME/qwen35"
work=$(mktemp -d /dev/shm/mtp-run.XXXXXXXX)
python3 -SB stage.py "$work/run"
cd "$work/run"
pwd
bash start.sh "$base" >look.log 2>&1
```

That terminal stays attached to the server. In a second terminal, change to the printed directory. Once `look.pid` exists, record startup, wait for the eight probes, then prime the additional graph sizes. The probes include normal and quick paths from the original installation. All measurements here use normal verification, including both prime runs.

```bash
set -e
umask 077
python3 -SB startup.py look
python3 -SB status9.py look --wait --memory
python3 -SB capture.py
bash measure.sh prime prime
bash measure.sh primeg prime --greedy
bash measure.sh control sweep --greedy
bash measure.sh contrast contrast
bash measure.sh greedy contrast --widths 234 --greedy
bash measure.sh edits edits
bash measure.sh editg edits --widths 234 --greedy
bash measure.sh everyday final
bash measure.sh hold hold
bash measure.sh editsback edits --widths 234
bash measure.sh checks audit
bash measure.sh fiction fiction --greedy
bash measure.sh patches patches --greedy
bash measure.sh essays five
bash measure.sh prefill
bash measure.sh concurrent
bash measure.sh concurrentback
bash stop.sh look
```

Each command refuses to overwrite its outputs. Run commands individually if necessary, allowing the GPU to cool between longer runs. If a command fails, close this private server from the same directory with `bash stop.sh look`. Keep `look.local`, `look.pid` and the log private. Copy only the named measurements (`*.jsonl`, `*.gpu`, `prefill.trace`, `concurrent.trace`, `concurrentback.trace`, `look.startup`, `look.startup-gpu` and `look.warm`) to a fresh copy of the offline data directory, keeping the original measurements separate.

## Second instance

Repeat the private launch in a fresh directory after the first server exits. Use `python3 -SB stage.py --longer "$work/run"` in place of the original staging command. Start the new server with `bash start.sh "$base" >look.log 2>&1` as before, then run these commands from the second shell in the new directory.

```bash
set -e
umask 077
python3 -SB startup.py look
python3 -SB status9.py look --wait --memory
python3 -SB capture.py
bash measure.sh xprime prime --widths 468
bash measure.sh xprimeg prime --widths 468 --greedy
bash measure.sh xprimea prime --widths 4a2 --greedy
bash measure.sh xdefault sweep --widths 40 --greedy
bash measure.sh xpatches patches --widths 468 --greedy
bash measure.sh xsmall edits --widths 864 --greedy
bash measure.sh xback patches --widths 864 --greedy
bash measure.sh xgreedy contrast --widths 468 --greedy
bash measure.sh xnew updates --widths 48a --greedy
bash measure.sh xconfirm updates --widths 64 --greedy
bash measure.sh xfresh fresh --widths 4a --greedy
bash measure.sh xstories fiction --widths 42a --greedy
bash measure.sh xnormal hold --widths 4a
python3 -SB client_check.py --live
bash measure.sh position
python3 -SB client_check.py --edits-live
bash stop.sh look
```

Copy the new `x*.jsonl`, `x*.gpu`, `client.trace`, `edits-cli.trace`, `position.trace` and `position.gpu` to the new measurements directory. Save the second instance's `look.startup`, `look.startup-gpu` and `look.warm` as `large.startup`, `large.startup-gpu` and `large.warm`. The client check compares the emitted text from the actual CLI to the corresponding direct HTTP replies. A code of `a` in the run list, or `-1` in the traces, selects automatic length. An explicit fixed-length call is validated against the draft counters. Automatic calls must have only 2, 4, 6 or 8 verified positions per step, as measured from the histogram.

To generate only the optional user-facing files, run `python3 -SB addon.py DIRECTORY` with an unused directory. Place the result directly under the existing Qwen home. See [the client instructions](CHAT.md). This uses the regular user launcher. Its limits differ from the benchmark scope. All source files and weights in the parent directory stay in place.

The last server comparison tests [instruction order](placement.py) on the same warm instance. Its four combinations are instruction first or last and four or six drafts. The order rotates in a balanced Latin square. The first 24 functions reuse the original tests and the [next 24](placement.json) are fresh. The [position table](position.csv) holds each variable fixed in turn. Its `exact_p` is the two-sided exact binomial test on edits whose pass status changed. The intervals in this table describe token throughput. The main metric for prompt order is successful edits per minute across the entire set, including failures in elapsed time. The model replies are never executed.

The last CLI check repeats the 24 fresh functions, alternating the order of the ordinary instruction-first call at four drafts and the `--edit` call at six drafts. This time the clock starts before launching a fresh Python process and stops when that process exits. It includes the complete response and timing information. It excludes the outer shell and SSH. The prompts, seeds, token limit and normal verifier agree with the two corresponding HTTP conditions. The check is a replication on the same model and prompts. It supplies no new independent test cases.

## Implementation boundaries

The private stage adds a [scheduler hook](window.py) for vLLM 0.36.0. The first server's dynamic schedule registers graph sizes for four, three and two draft tokens. The second registers eight, six, four and two. For a single request the hook picks the next draft count from the request's extra arguments, before asynchronous scheduling creates its placeholders. Other requests keep the configured schedule. The length comparison covers one active stream. The separate concurrency experiment uses the first schedule at batch sizes of one to four. Requests with no marker use four drafts at batch size one. The test does not change vLLM's installed source, the weights, the output projection, sampling penalties or the verification procedure.

The measured rate includes the entire HTTP request from sending its body through the final stream event. It excludes connection setup, CLI startup, server startup and metrics collection. First text means the first non-whitespace content. First reported token, internal prefill and queue time are separate, overlapping timers. The first five hundred milliseconds of a request can fit between GPU samples. Thermal counts describe whole runs. Linux stall counters record time when at least one task in the server scope waited. Some stalls overlap GPU work.

The primary rate is a pooled ratio, total tokens divided by total seconds. A 95% interval resamples prompt identities in pairs 5,000 times with seed 2425. It reflects variation across these selected prompts. Hardware, training data, deployment and sampling variability are outside its scope. The rate on identical answers is descriptive because requiring equality selects a subset. Capped prefixes can differ in content. For exact checks, every generated answer uses the same scoring rule at each width. No output is executed.
