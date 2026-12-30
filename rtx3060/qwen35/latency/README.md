# Smoother Qwen3.5-9B streams on Rake

For the current [Qwen3.5 chat profiles](../boost/README.md), log in to Rake and run `bash chat9.sh demo swift` for 9B or `bash chat9.sh demo swift4` for 4B from `~/qwen35`. This page describes the earlier Steady profile.

**A reply can average 97 tokens/s and still freeze for half a second.** The API can stop delivering text while the 3060 keeps generating. On this 16 GB host, keeping vLLM out of swap eliminated 45 pauses above 100 ms in eight matched requests with constrained reads. Quiet-disk generation speed stayed about the same.

[Explore the streams](compare.html) · [Run summaries](summary.csv) · [Every reply](timings.csv) · [Pauses](stalls.csv) · [Startup](starts.csv) · [Reproduce](REPLAY.md)

## Use it

Log in to Rake. From `~/qwen35`, run `bash chat9.sh demo steady` in the foreground. In a second shell, use the following commands.

```bash
cd ~/qwen35
python3 -SB status9.py demo --memory
echo "Write me a short essay about chocolate" | python3 -SB ask9.py demo --gaps
```

Wait for the status command to report ready before asking. Use `bash stop.sh demo` to shut it down. The original `head8`, `fast`, `lean` and `head4` profiles remain available. The launcher never starts a server automatically.

The new profile uses the same checkpoint, 8-bit output layer, 4-bit draft layer, four proposals and sampling parameters as `head8`. Both versions use vLLM 0.36.0. This comparison kept the seed at 359, temperature at 0.7, top-p at 1, thinking off, prefix caching off, output limit at 1,536 and context at 4,096. The two prompts produced the same 564-token cheese and 518-token chocolate replies in every matched run. No weights changed on disk.

## Installed server

The user-facing launcher was ready in 89.3 s on a quiet machine with the compiled kernels and Python cache already present. The [two direct client requests](results/ask9.stderr.txt) took 5.887 s for cheese and 5.219 s for chocolate, with the first text at 79 ms and 36 ms. Both outputs matched the timed traces byte for byte.

The following four requests repeated cheese twice and chocolate twice in 22.18 s. The four pasted terminal timings totaled 64.42 s, but they came from a different period of machine load. The matched comparisons below isolate swap behavior more reliably.

Four additional essays on spices, maps, bread and jazz averaged 96.8 tokens/s including first text. Across all eight instrumented requests on the installed server, first text arrived in a median 34.8 ms, the longest gap was 28.7 ms, and the API, engine and client recorded zero major page faults. The server's user scope reported 3.73 GiB after loading, including its charged file cache, and zero swap. Device memory is reported separately.

## What went wrong

On a busy host, two consecutive chocolate requests took 16.47 s and 5.24 s on the same server. First text appeared at 62 ms in both. In the slow run, device utilization fell to zero by the 5.7 s sample and stayed there. At 8.75 s, the client had received only 184 tokens. The final 334 reached it together at 16.47 s.

The API process accumulated 696 major page faults during that request. The engine and client recorded zero. During the stall, Linux repeatedly showed the API waiting on a memory page. A previous cheese stall coincided with the first periodic statistics report, but the later evidence did not establish the logger as the cause. The installed launcher keeps normal logging and metrics.

## What changed

The `steady` profile launches vLLM in a temporary [systemd user scope](https://man7.org/linux/man-pages/man1/systemd-run.1.html). It sets [MemoryHigh and MemorySwapMax](https://www.freedesktop.org/software/systemd/man/latest/systemd.resource-control.html) to 6 GiB and zero respectively. The first is a soft threshold for host memory, which includes the file cache. The second keeps the server's private data out of swap. Neither changes the system-wide swap settings. The scope ends with the server.

vLLM releases cached checkpoint pages after loading them onto the GPU. Restarting therefore reads the model from storage again. A private Python bytecode cache occupies roughly 166 MiB on disk and reduces repeated import work. Keeping anonymous memory resident trades host RAM for responsiveness. A competing build may have less memory available. File-backed code, CPU contention and GPU throttling can still cause pauses.

## Controlled comparison

Each cell summarizes four full requests on a freshly started server. Time is the sum of the four client request durations, including initial waits and excluding startup and idle time between prompts. The table compares the same launcher settings with swap allowed up to 1.5 GiB or disabled. Both arms used the 6 GiB soft limit. The **read limits were temporary test conditions** applied only to the isolated server after it reported ready.

| SSD reads during requests | Swap policy | Total time | Median first text | Worst text gap | Gaps >100 ms | API major faults |
|---|---|---:|---:|---:|---:|---:|
| Unrestricted | Allowed | 22.24 s | 49 ms | 29 ms | 0 | 4,872 |
| Unrestricted | Steady | 22.20 s | 38 ms | 28 ms | 0 | 0 |
| 2 MiB/s | Allowed | 22.87 s | 194 ms | 493 ms | 19 | 4,719 |
| 2 MiB/s | Steady | 22.20 s | 38 ms | 29 ms | 0 | 0 |
| 1 MiB/s | Allowed | 28.46 s | 546 ms | 2,804 ms | 26 | 4,811 |
| 1 MiB/s | Steady | 22.19 s | 37 ms | 28 ms | 0 | 0 |

Under the slower limit, the first chocolate request took 10.05 s with swap allowed and 5.23 s with Steady. Time to first text fell from 1,019 ms to 71 ms. The next chocolate request improved by only 0.41 s. An average speed alone obscures the difference a reader would notice.

Across all three pairs, median startup was 142.6 s with swap allowed and 89.1 s with swap disabled. Startup varied with SSD traffic, the compiler cache and previous runs. The read limits started after launch. The device used 8,635 MiB during chat and reached 9,539 MiB during observed starts. The memory limit applies to host RAM only.

These are short experiments on one RTX 3060, one SSD and two fixed English prompts. The test caps isolate sensitivity to storage delays. They do not reproduce the other jobs on Rake or establish a universal speedup. A faster SSD or more RAM could change the size of the effect.
