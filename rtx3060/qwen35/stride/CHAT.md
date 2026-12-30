# Qwen3.5-4B with adjustable draft length

This optional directory sits directly inside the existing Qwen3.5 installation on Rake. It shares the previous vLLM environment, compiler cache, model and headers. Private status and connection files stay in this directory. Launch one server at a time. Use a regular login with systemd user services. This version targets vLLM 0.36.0. It cannot serve 9B weights.

In the first terminal, leave the foreground server open.

```bash
cd ~/qwen35/stride
bash chat9.sh demo
```

In another terminal, wait for the eight startup probes and try the normal verifier. On a busy SSD the server may take several minutes to start. The wait command allows up to 30 minutes.

```bash
cd ~/qwen35/stride
python3 -SB status9.py demo --wait --memory
echo 'Write a 180-word story about a lost hat.' | python3 -SB ask9.py demo --temperature 0 --drafts 2 --gaps
```

Omit `--drafts` for four. Choose `2`, `4`, `6`, `8` or `auto` on an individual request without restarting the server. Auto starts at four and looks at the number of accepted tokens in recent steps. These settings apply to single requests. At higher concurrency the server chooses a draft length by batch size. All of these options use normal verification. They cannot be combined with `--quick`. The Sprint target uses approximate output scores. Check answers, including edits.

Use the same client for a full function edit. On 24 Python edits six drafts raised throughput from 261 to 279 tokens/s. The replies matched those from four on every task. Only 17 passed the strict exact-answer test. Use four for writing new code and ordinary chat. Two helped on greedy stories. The automatic option gained 2.2% across 36 mixed greedy requests and had no clear benefit for the sampled chat prompts.

```bash
python3 -SB ask9.py demo --edit 'Change the default size to 12.' --gaps <<'PROMPT'
def chunks(items, size=5):
    if size < 1:
        raise ValueError("invalid size")
    for i in range(0, len(items), size):
        yield items[i:i + size]
PROMPT
```

The `--edit` option puts the instruction after the Python function and requests only the complete edited code. It uses temperature zero, six drafts and a 768-token output limit unless you override them. On 24 new examples placing the instruction last raised exact passes from 8 to 14 at either draft length. Review the output before using it. This client prints suggestions to stdout. Redirecting output to your input filename would erase the source before the command starts.

These requests go to a local server bound to the loopback interface. Keep the run files private. See [sources and terms](SOURCES.md).

Use `--interactive` to enter one independent prompt per line. The default sampler uses temperature 0.7. The timing examples above specify greedy decoding. Default output is capped at 1,536 tokens. The context window holds 4,096 tokens including input. Use `--long` only with short inputs.

To free the card, run this command from this directory.

```bash
bash stop.sh demo
```

The previous profile remains available from `~/qwen35` with `bash chat9.sh demo sprint4` after this one stops.
