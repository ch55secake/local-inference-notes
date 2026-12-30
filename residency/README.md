# Why can the first word take seconds?

See also the [19.79-second delay on a warm edit](../projection/README.md#two-long-waits-on-a-warm-model). The [repeat comparison](../explorer.html#stalls/1) aligns the GPU samples with the wait before the first text.

The GPU can decode a short answer quickly once it is running. A local chat client still needs CPU code, the scheduler, the model worker and the streaming server to respond. These are measurements from an **already running** service under variable host load. They exclude loading the model and starting vLLM.

[First requests](controls.csv) · [Per-probe measurements](idle.csv) · [Original client timings](../rtx3060/qwen35/warm/commands.csv)

## Where time went

| Request | First text | API + engine major faults | Reads | Scope I/O stalls |
|---|---:|---:|---:|---:|
| Initial short request | 9,921 ms | 523 | 59.48 MiB | 5,351 ms |
| Next short request | 34 ms | 0 | 0 | 0 |
| First longer edit | 5,016 ms | 45 | 5.24 MiB | 2,954 ms |
| Same edit in the reversed pass | 77 ms | 0 | 0 | 0 |

Source records come from the [initial](../vocabulary/data/installed/result.jsonl) and [reversed](../vocabulary/data/installed-reverse/result.jsonl) passes. The reversed pass exercised two longer prompts before measuring the edits. It also changed order and ran at a different time. The observations link large delays to major faults and I/O contention. They do not isolate the cause of every millisecond. These counters cover a whole request. A scope can report pressure while a different part of the request makes progress, and memory and I/O stalls can overlap.

## Can a small set of warm library pages help?

The [helper](pages.py) looks at the presence and file flags for read-only mappings of shared libraries and the Python executable in the two processes belonging to the serving account. It deduplicates by file and offset. One arm holds those pages using separate read-only mappings in the helper. The other arm observes the same mappings without locking. This experiment does not read the server's address space or alter its mappings. Model files are excluded. No service identifiers are recorded.

After each calibration the [experiment](experiment.py) idles without polling the server, then submits one synthetic prompt. It checks the request count, verifies draft counts and aborts on another active GPU client or inadequate free RAM. The helper releases the locks when its mappings close. The budget is the lesser of 96 MiB and the existing per-process lock limit. It can still consume RAM needed elsewhere. A production system would need a different resource policy.

* In the first [45-second pair](data/pilot.jsonl), first visible text took 43.35 ms with no lock and 50.42 ms with 73.32 MiB held. Neither request faulted. The lock itself took 25.85 ms before the idle interval.
* The first [180-second trial](data/three.jsonl) took 42.96 ms with the pages held. Another experiment had started on the GPU before the control request. The guard stopped that trial before submitting it. The single observation provides no paired estimate.
* A separate [four-probe run](data/balanced.jsonl) completed all four 180-second intervals. The unprotected probes took 46.77 and 56.06 ms. With 41.13 MiB held, they took 43.93 and 48.85 ms. Preparing the two sets of locks took 28.85 and 20.06 ms. None of the four requests incurred a major fault. Host pressure varied across intervals, and the small time difference is insufficient to justify a persistent helper.

* The final [four five-minute waits](data/five.jsonl) gave 44.44 and 51.96 ms with roughly 41 MiB held, and 44.03 and 49.13 ms with no lock. No probe caused a major fault. During the first wait, the host recorded 106.02 s of memory pressure and 198.45 s of I/O pressure. The following unlocked wait had 5.73 s and 116.24 s respectively. The two conditions experienced quite different workloads.

The first calibration after the longer GPU study waited **1.44 seconds** with 26 major faults during the request. There were another 11 API faults during the preceding service check. The first three calibrations of the five-minute experiment took 299, 136 and 48 ms, with 198, 38 and zero major faults respectively. Warming the service to select the pages can itself hide the event we want to study.

All **11 probes after calibration** returned visible text within 57 ms, including all five unprotected ones. None reproduced the original 9.92-second event. The page sets also differed substantially between experiments. There is no evidence here for a fixed lock budget or a reliable cure for cold starts. The additional RAM planned for this host was absent throughout these measurements.

## Replay

```sh
python3 -SB residency/analyse.py
(cd residency && python3 -SB -m unittest test_pages)
```

A live repeat requires Linux, the pinned [Stride service](../rtx3060/qwen35/stride/CHAT.md) and an otherwise unused GPU. Run as its ordinary user. The following command creates a fresh working directory and leaves the results there. Keep the host's own service files private. Check available memory and your existing lock limit first.

```bash
set -e
umask 077
work=$(mktemp -d)
cp residency/{experiment,pages}.py "$work/"
cp rtx3060/qwen35/warm/{track,prefill,messages,sample,trial}.py "$work/"
python3 -SB "$work/experiment.py" "$HOME/qwen35/stride" demo \
  "$work/measure.jsonl" --idle 45 --wide --arms 01
```

Use a fresh output filename for each run. The later four-probe runs used `--idle 180 --wide --arms 0110` and `--idle 300 --wide --arms 1001 --cap 64`. Both include counters for the calibration calls and the initial idle check. The two pilots contain counters for the idle interval and actual probe only. The script never changes the system's locking limit. The [kernel documentation](https://docs.kernel.org/admin-guide/mm/pagemap.html) describes the presence bits. See also [mlock](https://www.man7.org/linux/man-pages/man2/mlock.2.html) for mapping lifetime and [Linux pressure stall information](https://docs.kernel.org/accounting/psi.html) for interpretation of the counters.
