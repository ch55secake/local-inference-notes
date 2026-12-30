# Timing a prompt from the shell

The original Python client reports how long it waits after connecting to vLLM. A fresh invocation also has to start Python, load the libraries and open the connection. The [Go client](ask.go) is an optional way to send the same request from a short-lived command. Both clients talk directly to the existing service over loopback. There is no background helper.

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

Keep endpoint and service files private. Only `prime.jsonl` and `result.jsonl` are needed for the offline timing analysis.
