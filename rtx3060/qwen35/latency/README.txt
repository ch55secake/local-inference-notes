Qwen3.5-9B on Rake

Log in. Check whether the server is already running.

  cd ~/qwen35
  python3 -SB status9.py demo --memory

If it is stopped, start it in the foreground. Use one server at a time.

  bash chat9.sh demo steady

Use a second shell for requests. Wait until status9.py says ready.

  cd ~/qwen35
  python3 -SB status9.py demo --memory
  echo 'Write me a short essay about cheese' | python3 -SB ask9.py demo --gaps

Use --gaps to see the longest pause between pieces of text. Timing
starts at the request, after the client has connected. The default
seed is 359. Use another --seed for a different sample.

Stop the server and release the GPU with

  bash stop.sh demo

Steady uses the same model, 8-bit output layer and predictor as head8.
It runs the server in a temporary systemd user scope with swap disabled
and a soft 6 GiB host memory limit. The GPU has its own memory. Steady
releases cached checkpoint files after copying the weights to the GPU.
This frees host RAM, and the next start reads the weights from disk.
It also keeps a private Python bytecode cache under engine-cache/pyc-9.

The first launch can take several minutes on a busy SSD. The steady
profile needs a systemd user session. The original profile remains
available with bash chat9.sh demo head8. Use fast to keep the original
output precision, head4 for lower precision or lean for a smaller
predictor. The profiles can produce different answers.

The OpenAI-compatible endpoint is loopback-only. The model name is
bench. Keep demo.local private. No service starts at boot.
