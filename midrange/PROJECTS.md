# Switching between three changing files

Projects is an **experimental** single-user client for Qwen3.5-4B AWQ on a 12 GiB RTX 3060. It uses BF16 attention and a 131,072-token window including output. The worker left about **350 MiB of free GPU memory** on our machine. Use a free GPU and keep other heavy jobs off the host while testing. The model stays on the GPU. This package contains code and sample logs only.

For this experiment we changed one value near the end of each of three 33K to 65K Python archives and then restored the originals. Keeping up to four earlier recurrent states per remembered path allowed all six returns to reuse a prefix. Early changes or a different order can still force a full read. Project and server settings affect results.

## Launch

Extract `projects.zip` beside the other clients under an existing `~/qwen35` installation. It needs the same vLLM 0.36.0 environment, model, headers and caches as the other clients. Open two terminals as the owner of the installation.

```bash
cd ~/qwen35/projects
sha256sum -c SHA256SUMS
RAKE_YIELD_TO_BUILD=1 python3 -SB temperatures.py --serve demo
```

Leave the supervisor in the foreground. It watches Linux k10temp, NVMe and NVIDIA readings and stops its own process group at 84°C on the CPU, 70°C on the drive or 80°C on the GPU. Missing or invalid sensor readings and reported GPU thermal slowdown also cause a stop. These local limits cannot guarantee safety or stop heat from other workloads. Ctrl-C interrupts this server.

The optional `RAKE_YIELD_TO_BUILD=1` also checks for a GitHub Actions `Runner.Worker` process on each GPU reading. If a worker appears, the supervisor stops the server and an in-flight request can fail. This check requires `pgrep`. It leaves the build alone. Restart the server once the host is free and cool.

## Try three logs

In the second terminal run the commands below. The exercise uses three synthetic deployment logs, asks for the original tickets, changes each one and restores all three. The client checks the answers and deletes its temporary documents. Reported first text starts at submission inside the client. The pauses between calls and command startup are separate.

```bash
cd ~/qwen35/projects
python3 -SB status9.py demo --wait --memory
RAKE_WAIT_FOR_BUILD=1 RAKE_COOL_GAPS=1 python3 -SB try_projects.py demo
```

The two optional environment variables tell the exercise to wait for build workers and add cooling pauses. They do not change the interactive client. The exercise can take several minutes. Earlier requests can already be cached. For a control use `--checkpoints ends` on a fresh server.

## Use your own documents

Pass a local UTF-8 file. Keep the same server running and submit separate questions about the files in turn.

```bash
printf '%s\n' 'What is the default timeout?' | python3 -SB ask9.py demo --context server.py --temperature 0 --gaps
python3 -SB ask9.py demo --context releases.txt --chat --gaps
```

The default `--checkpoints tail` gives priority to up to four available states near each remembered file end. Try `--checkpoints spread` for changes at different positions. Use `--checkpoints ends` to skip those extra refreshes. The server uses the first full page to recognise a file for priority decisions. If files begin identically they may compete for one entry. The engine still checks actual token prefixes for reuse.

In a chat, type `:reload` after saving. A changed file clears previous turns. Use `:reset` to clear history without rereading the document. Ctrl-D ends the client. This private server can retain text pieces in memory. Use `--no-text-cache` to bypass that feature and stop the server to release the cache.

The server reserves four draft tokens. Both chat and `--edit` default to four proposals with block verification against the Sprint scorer. Sprint approximates the vocabulary projection. Exact matches on the retrieval exercise do not establish accuracy on open-ended coding tasks.

```bash
bash stop.sh demo
```

[Sources and terms](../rtx3060/qwen35/warm/SOURCES.md)
