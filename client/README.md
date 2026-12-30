# Timing a prompt from the shell

The original Python client reports how long it waits after connecting to vLLM. A fresh invocation also has to start Python, load the libraries and open the connection. The [Go client](ask.go) is an optional way to send the same request from a short-lived command. Both clients talk directly to the existing service over loopback. There is no background helper.

[Paper](../pdf/02-command-latency.pdf) · [Paired results](paired.csv) · [Full timing table](summary.csv) · [Raw observations](data/result.jsonl) · [Warmup](data/prime.jsonl)

## Which command should I use?

[Compare four clients on the same cheese essay](../explorer.html#command/25). The first text appeared after 77.7 ms in a fresh Python process and 34.1 ms in one already running. Each printed the same 495 tokens. Switch to **Client timer** to see what the clients reported.

For repeated chat, keep `python3 -SB ask9.py demo --interactive` open in the server directory. Each line starts a separate request. This already gave **33.4 ms** median time to first text. For an application or script that starts a new command on every request, the Go executable is almost as quick.

[![Time to first text by client and process lifetime](latency.svg)](open_summary.csv)

In the [28-message comparison](open_cases.csv) the four ways of sending prompts returned identical replies on every prompt. Each delivered 14,173 tokens with all 28 responses stopping naturally. New Go commands produced visible text a median **40.03 ms earlier** than new Python commands, with a 95% paired interval of 39.45–40.55 ms. Keeping Python open saved 42.27 ms against launching it each time. For the two open clients, the difference was −0.41 ms and its interval included zero. The remaining differences are small relative to the time spent generating long responses.

The same 495-token cheese essay took 2.585 s through exit in a fresh Python process and 2.534 s in Go. A one-sentence invitation took 107 and 58 ms. Across these messages a fresh Go command saved **1.82% of total time**. The 31.5% result below applies specifically to short commands.

[All contrasts](open_pairs.csv) · [Startup](open/startup.json) · [Four primers](open/prime.jsonl) · [112 observations](open/result.jsonl)

## Fresh commands

On a warm server the first visible character took a median **73.90 ms with Python and 35.52 ms with Go**. Both clients delivered the same reply, token count and stop reason on all 60 pairs. This includes the mistakes. Both passed 36 of the 60 checks across the two passes.

| Measurement | Python | Go |
|---|---:|---:|
| Median first visible character, from process launch | 73.90 ms | 35.52 ms |
| 95th percentile | 77.68 ms | 37.75 ms |
| Longest wait | 276.30 ms | 42.10 ms |
| Median first text reported inside the command | 33 ms | 32 ms |
| Median prefill reported by vLLM | 26.35 ms | 26.24 ms |
| Median time through exit | 154.92 ms | 101.52 ms |
| Median CPU time used by the command | 52.31 ms | 6.11 ms |
| Cumulative elapsed time, 760 tokens each | 9.18 s | 6.29 s |

The difference between the first-text medians was **38.38 ms** with a 95% paired bootstrap interval of **37.95 to 38.77 ms**. The median within-pair difference was 38.75 ms. Go returned the first text sooner in 60/60 pairs and exited sooner in 58/60. The first-text advantage was 38.08 ms with Python first and 38.46 ms with Go first. The timer includes child startup, pipe delivery and scheduling. Python starts its internal timer after connecting and Go starts just before connecting. The parent uses the same external clock for both.

Short jobs benefit most. Across these 60 calls, the commands spent 31.5% less time in total. On a lengthy reply a fixed 38 ms saving accounts for a much smaller fraction. If you already use an open interactive client, you pay the process startup cost once.

The first primer took 979 ms with 415 major faults across the API and engine. The next primer took 45 ms with no such faults. Python happened to be first. Comparing these two primers would confound runtime startup with server readiness. Keeping the service warm matters more than the choice of client in that situation.

## Build and use

The benchmark installation is the Linux [Stride client](../rtx3060/qwen35/stride/CHAT.md) for Qwen3.5-4B. Run the binary from that directory as its owner or give `--dir` the full path. The new client reads the same private readiness and endpoint files. It checks that the vLLM process, user, directory and port match. Use one of the following builds with Go 1.24 or later. No external packages are required.

```sh
# On Linux
go build -trimpath -buildvcs=false -ldflags="-s -w" -o ask client/ask.go

# From another machine targeting Linux on x86-64
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -buildvcs=false -ldflags="-s -w" -o ask client/ask.go
```

On the GPU host, the following examples assume a running server named `demo`. The command prints text to stdout and timing to stderr. The terminal example keeps the client open. Each line is independent.

```sh
printf '%s\n' 'Write a two-line invitation.' | ./ask demo --dir "$HOME/qwen35/stride" --gaps
printf '%s\n' 'def size(n=8):' '    return n' | ./ask demo --dir "$HOME/qwen35/stride" --edit 'Change the default to 12.'
./ask demo --dir "$HOME/qwen35/stride" --interactive
```

Use `./ask --help` for every flag. The timing printed by either client excludes process startup. The new client starts its request clock before connecting. It accepts a single ready server with private Linux state, a seed between zero and 2³¹−1, up to 1 MiB of input and a 180-second total HTTP deadline. The input must fit the server context. It uses the existing default of normal verification. The optional relaxed flags remain available for historical comparisons and can cause incorrect or repetitive output. Treat generated text as untrusted.

## Design before timing

The principal outcome is the change in median elapsed milliseconds from **before creating the process** to the first non-whitespace UTF-8 character read from the pipe. This includes starting the runtime, reading stdin, checking readiness, connecting, prefill and the first stream transfer. Also record time to first byte, time through process exit, reported time to first text, token counts, client CPU, page faults, server prefill and exact replies.

Reuse the [30 short checks](../rtx3060/qwen35/stride/data/checks.jsonl) at their original seeds, temperature 0.7, limit of 96 tokens and four proposals. Launch a new process per request. Alternate which client goes first and reverse each pair in the second pass. Two priming requests on a different prompt are kept separately. Require exactly one completed prefill per request and an idle single-stream server. Use the installed `python3 -SB ask9.py` command. All measurements are made by the same parent process. Include both orders, retain outliers and resample by prompt, with the two passes grouped. Also report the median paired difference and compare complete answers, stops and correctness. A reduction in command overhead does not imply higher model throughput.

## Open-client control

After measuring the short commands, we planned a separate test on [24 longer messages](../vocabulary/fresh.json) plus four everyday prompts, including the short chocolate and cheese essays. Compare fresh commands with keeping the same two programs open using `--interactive`. Every message remains independent. Use four proposals, normal verification, seed 359, temperature 0.7 and a 1,536-token cap throughout. Rotate the four methods through each position seven times. Preserve all replies and timing outliers. Four primes, starting with Go, are recorded separately.

The primary contrast still compares the two fresh commands. The two open clients serve as a control for process startup. Their timer starts when the parent writes a line into an existing pipe. Their completion timer ends at the last output and timing line. The fresh programs also pay to exit. Report prompt-to-first-text and total time separately. The driver pauses between groups if host memory is busy or the GPU is hot.

## Reproduce

Run from the repository root. The first command checks request construction without contacting a real service. It captures the original Python client's HTTP messages under simulated I/O. The Go tests compare the decoded JSON in twelve modes, including edits, writing, variable draft lengths and relaxed verification. They also exercise ownership checks, streaming, incomplete responses and redirects on loopback.

```sh
python3 -SB client/parity.py
(cd client && go test ask.go ask_test.go && go vet ask.go ask_test.go)
python3 -SB client/prepare.py /path/to/fresh-client-stage
```

For a live trial copy that stage and the built `ask` binary to an empty private directory on the prepared Linux host. Run from that directory.

```sh
sha256sum -c SHA256SUMS
python3 -SB measure.py "$HOME/qwen35/stride" demo
```

The measured binary was built with Go 1.26.5, with CGO disabled, for Linux on x86-64. Its 6,471,842 bytes have SHA-256 `b4c41426f0bab17c0477a61fd685a3eb60a452999d317b333f9f6be46b6dddf2`. The executable is optional and stays outside Git. To build it alongside the complete archive, run `python3 -SB scripts/export_kit.py ../my-inference-kit --linux-client` from a clean checkout. Other Go versions can produce a different binary.

The [preparation script](prepare.py) records checksums for both Python files against the [installed versions](../provenance/installed.json). The live measurements run under one unprivileged Linux account. The two commands use the same directory, service, foreground scheduling and pipes.

Keep endpoint and service files private. Only `prime.jsonl` and `result.jsonl` are needed in `client/data` for the [offline timing analysis](results.py). To repeat the open-client control use another fresh stage and `python3 -SB reuse.py "$HOME/qwen35/stride" demo`. Transfer `startup.json` as well as the two JSONL files to `client/open`.

```sh
python3 -SB client/results.py
python3 -SB client/compare.py
python3 -SB client/latency.py
```
