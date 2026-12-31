# Using Qwen with a changing file

This optional client is tuned for one person working with **32,768 to 65,536 input tokens** on Rake. Input, chat history and replies share a 131,072-token budget. It needs the existing Qwen3.5-4B AWQ installation, vLLM 0.36.0, its build headers and a user systemd session on the RTX 3060 host. The launcher shares the parent's existing weights and compiler cache. Use one server at a time.

## Start the server

On Rake, open a terminal as the owner of the installation. Keep it open while using the server. The following command starts one foreground server with the temperature checks used for validation.

```bash
cd ~/qwen35/focus
python3 -SB temperatures.py --serve demo
```

For one reading without launching a model, use `python3 -SB temperatures.py`. The underlying launcher is `bash chat9.sh demo`. Running that launcher directly omits the sensor checks.

This optional supervisor reads the GPU, CPU and NVMe sensors during startup and inference. It checks the CPU and NVMe about four times a second and queries the GPU roughly every 1.4 seconds. It prints every tenth combined reading and exits with the server. The polling interval can grow if a command stalls. With `--csv` the combined readings go to standard output. A CPU or NVMe cutoff between GPU readings appears on standard error. It stops its own process group at a GPU reading of 82°C, CPU reading of 90°C or NVMe reading of 70°C. It also stops on a sensor error, a reported GPU thermal slowdown or a reported zero fan speed at or above 72°C on the GPU. These are local test cutoffs. The script expects a single NVIDIA GPU and Linux `k10temp` and NVMe sensors. It takes the highest reported CPU and drive readings. It cannot detect every fault, cool other jobs or guarantee safety. It leaves power limits, fan controls, CPU settings and other services alone. A terminated process may leave its private endpoint files behind. Use the stop command below to clear them.

Open a second terminal as the same user. Wait for model loading and warmup before timing any requests.

```bash
cd ~/qwen35/focus
python3 -SB status9.py demo --wait --memory
python3 -SB ask9.py demo --chat --context README.md --gaps
```

Replace `README.md` with any local UTF-8 text file. Questions and answers stay in the chat client's memory. Type one question per line. Ctrl-D ends the client. The server stays available.

## Try a long file

In the second terminal, run this command against the loaded server. It uses a temporary copy of a synthetic deployment log included in the package. The first question may take around half a minute at 65K.

```bash
python3 -SB try_file.py demo --size 65536
```

Choose `32768`, `49152` or `65536`. The sizes name the original test prompts. Chat formatting and history change the actual counts. The command checks five answers and prints input tokens, reused tokens, time to the first reported output token and time to the first visible text. Both waits are in milliseconds. It asks a follow-up, resets chat history, changes one ticket near the end, reloads and undoes the change. An earlier trial can leave either version cached. Stop and restart the server to measure a completely fresh first read.

## Chat controls

| Action | What the client sends next |
|---|---|
| Ask a follow-up | The document, earlier turns and the new question |
| Type `:reset` | The loaded document and the next question |
| Save a changed file and type `:reload` | The updated document and the next question. Earlier turns are cleared. |
| Type `:reload` with an unchanged or unreadable file | The previous document and turns stay in place. |
| Start with `--interactive` in place of `--chat` | Independent questions on the same file. `:reload` works here too. |

The server checks for exact token matches at the start of each request. A change near the beginning can require almost a full read. An addition at the end can be much cheaper. `--gaps` reports reuse, time to the first reported token, time to the first nonblank text and pauses in the stream. The clock starts when the client submits the prompt. Both waits include client setup and counting the question tokens. They exclude launching the script, reading the file and typing the prompt. The streaming rate measures output after the first group of tokens. Clearing the chat leaves the server cache intact. Stopping the server clears the GPU cache.

For requests with an attached file, Focus also keeps up to 96 text pieces and their token IDs in the server's RAM. This saves CPU time on repeat questions and works independently of GPU prefix matching. Each piece includes at most 12,288 characters. Prompts shorter than 16,384 characters, prompts without suitable line breaks and unsupported tokenizers use the original path. Pass `--no-text-cache` to bypass CPU reuse for the session. To release previously cached text, stop the server. Use this profile on a private single-user endpoint.

## Single requests and code edits

```bash
printf '%s\n' 'Give three practical takeaways.' | python3 -SB ask9.py demo --context README.md --gaps
printf '%s\n' 'Write a short letter to a friend about cheese.' | python3 -SB ask9.py demo --gaps
printf '%s\n' 'def retries():' '    return 3' | python3 -SB ask9.py demo --edit 'Change the return value to 5.' --gaps
```

For `--edit`, pass one Python function on standard input. The default is greedy decoding with six drafts. If you also pass `--context FILE`, Focus sends the file and the edit in two consecutive user messages. This helps Qwen identify the right function when the reference contains other examples. The default response streams as written, which can include Markdown fences.

```bash
python3 -SB ask9.py demo --context project.txt --edit 'Change the timeout to 45.' --bare-function < function.py
```

Use `--bare-function` to wait for the complete answer, strip one enclosing Python or unlabelled code fence and check for a single Python function with the same name. The client prints nothing on standard output if the check fails. Omit this option for renames and inputs outside that format. Parsing cannot verify the logic. Review the suggestion before applying it. No code is run or saved by the command.

Ordinary chat uses four draft proposals, block verification and a 1,536-token reply limit. `--long` reserves 8,192 reply tokens. Use `--max-tokens N` for a custom limit. `--temperature 0` requests greedy decoding. `--drafts` supports `2`, `3`, `4`, `6`, `7`, `8` and `auto`. For a near-verbatim passage already in the prompt, try `--drafts 7`. That setting shortened all 36 paired transcriptions across both cache formats after both paths had warmed the same passage. More proposals can slow down original writing. Leave `--quick` and `--raw` off for everyday use. They can produce repetitive text.

The main model reads the entire input. Only its short proposal calls use a subset of cached pages. The attention cache is BF16. The Sprint output scorer is approximate, and changes to GPU arithmetic or sampling can change an answer. The server listens on loopback. Keep its endpoint file private.

## Stop the server

```bash
cd ~/qwen35/focus
bash stop.sh demo
```

See [sources and terms](../rtx3060/qwen35/warm/SOURCES.md).
