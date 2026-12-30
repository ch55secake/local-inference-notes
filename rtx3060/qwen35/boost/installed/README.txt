Qwen3.5 on Rake

In your first terminal, run

  cd ~/qwen35
  bash chat9.sh demo swift

Use swift for 9B. For the faster 4B model use swift4 in place of swift.
Start only one server. Both profiles serve text on the 3060 with vLLM.
They use 4-bit checkpoint weights and an 8-bit output projection. The
4B model is smaller and can make different mistakes.

In another terminal, wait until the status command says ready.

  cd ~/qwen35
  python3 -SB status9.py demo --memory
  echo 'Write me a short essay about cheese' | python3 -SB ask9.py demo --gaps

For a faster first draft, try the same request with --quick added.

  echo 'Write me a short essay about cheese' | python3 -SB ask9.py demo --quick --gaps

The normal setting checks the whole proposed block. On a single sampled
request --quick uses FLy with a one-token window. It may accept a token
that the normal verifier rejects. Use it for rough prose where mistakes
are easy to fix. Omit --quick for code, precision or repeatable comparisons.
You can switch per request. Greedy decoding with --temperature 0 always
uses normal verification. Concurrent requests can fall back to normal
verification when they share a batch.

The seed is 359 by default. Pass --seed with another number to vary the
answer. Timings exclude starting the server and connecting to it. --gaps
also reports the longest pause between pieces of text. First launch can
take a few minutes if vLLM must compile kernels or if the disk is busy.

To release the GPU, run

  bash stop.sh demo

Other profiles remain available. Use bash chat9.sh demo steady for the
previous 9B settings. The default when no profile is specified is fast.
The original lean, head8 and head4 profiles also remain available.

Swift and swift4 need a systemd user session. The server cannot use swap.
With 10 GiB or more of available RAM, the launcher reads up to 4.5 GiB
of the model in parallel with startup and uses an 8 GiB soft host memory
limit including file cache. On a busier host it skips this read and uses
a 6 GiB soft limit. The server releases the checkpoint file cache after
loading. The model and virtual environment stay on disk.

The model name is bench. The endpoint listens only on the loopback
interface. Keep demo.local private. Nothing starts automatically at boot.
