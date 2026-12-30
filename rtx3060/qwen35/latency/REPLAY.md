# Measurement notes

These files extend the Qwen3.5-9B vLLM installation on Rake. The archive includes launcher and analysis code, measured replies, GPU samples and Linux counters. The checkpoint, virtual environment, API keys and private endpoint files stay on the machine. See [the user guide](README.txt) to use the installed profile.

## Review the evidence offline

Run the commands below with Python 3.10 or newer in the directory containing this file. No model, GPU, network access or third-party package is needed.

```bash
python3 -SB review.py
python3 -SB viewer.py
```

Open [compare.html](compare.html) locally. Select a test condition, choose the request in the sequence, then move the time slider. The plot shows cumulative delivered tokens. A single stream event can deliver several tokens, including the final stop token. The timing tables report the first non-whitespace content and gaps between nonempty content events. The viewer checks that both replies in a pair are identical before plotting them.

The local [summary](summary.csv) sums complete request durations and excludes the two-second pauses between stress-test requests. [Timings](timings.csv) includes individual request timings and reply hashes. [Stalls](stalls.csv) lists visible gaps strictly longer than 100 ms. A fault count for one gap spans the closest enclosing samples, taken about every 90 ms. Overlapping sampling windows can count the same fault twice. The summary always uses the first and last samples of a request.

The client measures elapsed time from a connected loopback request to the final stream marker. Streaming throughput covers only the token events after the first one, divided by the time between the first and last token events. The client's timer excludes Python startup, SSH and terminal rendering. GPU utilization is sampled at about 500 ms intervals, so the last active sample cannot establish an exact completion time.

## How the comparison was run

The device was a 12 GiB RTX 3060 on an AMD Ryzen 5 3600 host with 15.53 GiB of usable RAM, 4 GiB swap and a SATA SSD. The checkpoint was [cyankiwi/Qwen3.5-9B-AWQ-4bit](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit). The pinned revision is in [models.json](models.json). Each test ran a single streaming request at a time on vLLM 0.36.0. Hardware and Python packages are recorded under `results/`.

The matched trials started a fresh server for each row. The underlying `fast9.sh` command used `9b p4s96` with `RAKE_HEAD_BITS=8`, `RAKE_DRAFT_BITS=4`, `RAKE_GPU_FRACTION=0.83` and `RAKE_STEADY=1`. Both arms enabled the same bytecode cache and vLLM checkpoint cache release. The control allowed up to 1.5 GiB of swap. Steady allowed none. Both used the same [6 GiB soft memory limit](https://docs.kernel.org/admin-guide/cgroup-v2.html). This reproduces pressure on the server without filling the rest of the machine with synthetic work.

| Server tags in order | Read limit after readiness | Request order | Result files |
|---|---|---|---|
| `cap0a`, `cap2a` | Unrestricted | Cheese twice, chocolate twice | `cap0aa`, `cap2aa` |
| `io0a`, `io2a` | 2 MiB/s | Cheese twice, chocolate twice | `io0aa`, `io2aa` |
| `io2b`, `io0b` | 1 MiB/s | Chocolate twice, cheese twice | `io2ba`, `io0ba` |

The digit 0 denotes the control and 2 denotes Steady. In the storage trials a temporary system scope held only the test server and its children. The per-device cgroup `io.max` read limit on Rake's SSD was set after readiness, then cleared before stopping that server. The client was outside the scope. The limits read back from the kernel appear in each storage trial's JSON records. These artificial limits isolate a failure mode. They are absent from the user launcher.

The [startup table](starts.csv) uses Linux process start time through the first sample that saw an application-ready log line. Polling resolution was 500 ms for the controlled runs. A blank phase means two events occurred within one sample. Identical flash attention and sampling kernels had already been compiled. File cache state, GPU temperature and background traffic can still vary.

## Inspect a new run

For a new measurement in a copy of the installed environment, place the benchmark scripts next to the launchers. Use an unused name. In one shell run `bash chat9.sh replay steady >replay.log 2>&1`. In a second shell in the same directory, wait for the PID file to exist before running the following commands.

```bash
python3 -SB startup.py replay
python3 -SB status9.py replay --memory
engine=$(grep -m1 -oE 'EngineCore pid=[0-9]+' replay.log | cut -d= -f2)
python3 -SB trial.py replay sample cchh --engine "$engine" --idle 2
bash stop.sh replay
```

The test uses `c` for cheese and `h` for chocolate. Additional prompts cover spices, maps, bread and jazz. Use `--metrics` to read the server's prefill counters between requests. The main pressure comparisons omitted metric reads to match the user client more closely. New traces are written to the current directory. Archived evidence is only read from `results/`.

## Exploratory runs

* `first` recorded a 534 ms API stall. In the same session, `ref1`, `pin1`, `pin2` and `ref2` alternated ordinary operation and a 384 MiB per-process RAM lock. Both conditions were smooth once warm. The installed profile uses no memory locks.
* `glide1a` recorded the 7.7 s pause under real host load. vLLM released the checkpoint cache after loading. While loading, the test also advised Linux to release the completed first shard when the API's swap usage grew past 1 GiB. The [Linux cache hint](https://man7.org/linux/man-pages/man2/posix_fadvise.2.html) leaves the checkpoint files unchanged. A proposed logger setting did not suppress the periodic statistics output.
* `glide2a` tried smaller groups of safetensors reads. The other jobs had finished, so this run does not isolate the loader's effect. The installed profile uses vLLM's standard weight reader.
* `q9verify2jds` used the installed user launcher. Two direct `ask9.py` requests preceded `installed`, which repeated the four essays and added four new subjects. The direct client's timing output is saved separately.
