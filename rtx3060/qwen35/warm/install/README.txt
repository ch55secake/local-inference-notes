Qwen3.5 on Rake

Start one vLLM server. Keep that terminal open.

  cd ~/qwen35
  bash chat9.sh demo sprint4

In another terminal, wait for "demo is ready" or just send the message.
The client waits for the selected server to finish its warmup.

  cd ~/qwen35
  python3 -SB status9.py demo --wait --memory
  echo 'Write me a short essay about cheese' | python3 -SB ask9.py demo --quick --gaps
  echo 'Write me a long essay about cheese' | python3 -SB ask9.py demo --write --long --gaps

To avoid starting Python for each message, keep the client open.

  python3 -SB ask9.py demo --interactive --quick --gaps

Enter one prompt per line and press Ctrl-D to leave. Each reply is
independent. The client sends no earlier prompts or replies. For a single
multiline prompt use the regular pipe command without --interactive.

To release the GPU, run

  bash stop.sh demo

Choosing a mode

  No flag     Use normal block verification. Start here for everyday requests.
  --write     Use the Qwen non-thinking writing settings. These apply a
              presence penalty to discourage loops and encourage variety.
  --quick     Relax verification on a single sampled request. The new quick
              setting uses a top-20 filter and a 1.08 repetition penalty.
  --quick --write
              Relax verification with the writing settings.
  --quick --raw
              Reuse the original unrestricted quick sampler. This can be
              faster. Long replies may repeat whole paragraphs or invent facts.

Both quick modes and raw sampling are for rough drafts. Check claims before
using them. Leave --quick off for code, precise answers or important details.
A batch with other requests may use normal verification. The quick flag is
per request. You can change it without restarting the server.

The default output cap is 1536 tokens. A "finish length" message means
generation stopped at a limit. For a short prompt, --long allows up to 3584
output tokens. Use --max-tokens N for a different limit. The rendered prompt
and response together must fit 4096 tokens. The default seed is 359. Use
--seed N to change it. Temperature defaults to 0.7. --temperature 0 uses
greedy decoding and cannot be combined with --quick or --write.

Server choices

  sprint4   4B with a smaller English draft shortlist, a 4-bit output
            projection and a second pass with the original output weights
            on leading candidates. The scoring is approximate.
  swift4    4B with the previous 8-bit output projection and draft settings.
  swift     9B with an 8-bit output projection.

All three support the flags above and require a systemd user session.
The target still scores the full vocabulary. The English draft is tuned for
writing. The size of the model, quantization, sampling and relaxed verification
can all affect an answer. The other 9B choices are steady, fast, head8,
head4 and lean. Starting without a profile still selects fast.

Startup and timing

These three interactive profiles load the model and run eight local probes
of up to twelve tokens each. The ready message means they finished. A busy
SSD or kernel compilation can take minutes. The helper exits immediately
after warmup. There is no keepalive. Ask with --no-wait to fail promptly
while loading. If the client waits for startup it also reports time including
that delay. --gaps shows first reported token and pauses between visible
pieces of text. One piece can contain several tokens. Stream speed excludes
the wait for the first reported token.

Use python3 -SB status9.py demo --memory for a snapshot at any point.
With --wait it reports the counters at readiness. The I/O total measures
the time with at least one task in the server scope waiting for I/O.
A rising total can help explain long loads on a busy host. It includes
startup and any earlier calls on that server.

The vLLM scope cannot use swap. The soft host memory limit is 6 GiB.
It rises to 8 GiB if available host RAM is at least 8 GiB for 4B or 10 GiB
for 9B. The 4B launcher hints which library pages to read when memory allows.
With at least 10 GiB available, both sizes can read ahead up to 4.5 GiB
of model data. vLLM releases cached checkpoint pages after loading. A
restart will have to read the weights again. These settings apply only
to the server scope.

The API model name is bench. The endpoint listens on loopback. Keep the
.local files private. Nothing starts at boot. For source credits and terms,
see swift/rake_swift/SOURCES.md.
