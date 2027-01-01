# Client variants for reproducing the papers

[Quick start](../README.md#on-the-gpu-host) · [Detailed measurements](README.md) · [Protocol](PROTOCOL.md) · [Exporter](../scripts/export_long.py)

## Choose a client

**Use Last Step for chat, files and edits.** From the checkout, run `python3 -SB scripts/export_long.py ../laststep.zip`. It packages the measured BF16 worker with mixed FlashAttention 2 and Triton, the dense-page copy change, refresh through the last prefill chunk, file priority, optional preload and verified source drafts. The archive matches the explicit `--laststep` build byte for byte.

For the optional INT8 attention cache use `python3 -SB scripts/export_long.py ../focus8.zip --focus8`. This is a separate measured file client. It supports `--chat --context FILE` and omits `--keep-file`, `--preload` and `--source-drafts`. The model weights are AWQ in both builds.

Extract one archive into a fresh directory under the prepared `~/qwen35` parent. The selected profile determines the directory inside the ZIP, regardless of the destination filename. Run `sha256sum --quiet -c SHA256SUMS` inside that directory before starting a server. Follow the [two-terminal instructions](../README.md#start-one-server).

## Prepare a fresh host

Skip this step if you already have the prepared 4B installation. For a new installation use the repository checkout on a Linux GPU host. The recorded environment used Python 3.12, matching development headers, a C++ compiler, uv and a compatible NVIDIA driver. Check the [hardware and software inventory](../rtx3060/qwen35/warm/data/hardware.txt) and [package versions](../rtx3060/qwen35/warm/data/requirements.txt) first.

The launcher needs a systemd user session. The supervisor reads a single NVIDIA GPU, Linux `k10temp` CPU sensors and an NVMe temperature sensor. Run the following in Bash from the repository root. The sensor check runs once without loading the model. The following commands then create a new `~/qwen35` and download the pinned packages and [4B checkpoint](../rtx3060/qwen35/warm/models.json). The subshell stops if the directory already exists or a step fails.

```bash
(
  set -eu
  umask 077
  python3 -SB midrange/temperatures.py
  host="$HOME/qwen35"
  setup=rtx3060/qwen35/warm
  mkdir "$host"
  mkdir "$host/engine-cache" "$host/headers"
  uv venv --python /usr/bin/python3.12 "$host/.venv"
  uv pip install --python "$host/.venv/bin/python" -r "$setup/data/requirements.txt"
  bash "$setup/prepare.sh" q35-4b "$host/models/q35-4b"
)
```

The launcher checks that `headers/` exists even when the system supplies Python headers. In that case the directory can stay empty. The [download script](../rtx3060/qwen35/warm/fetch_model.py) creates `models/q35-4b/` and checks each downloaded file. The historical [Sprint replay](../rtx3060/qwen35/warm/REPLAY.md#measure-on-a-server) uses its own `install/` directory.

Return to [Prepare the client](../README.md#prepare-the-client) to export and extract the ZIP. To export directly on the GPU host, run `python3 -SB scripts/export_long.py "$HOME/qwen35/laststep.zip"` once from the repository root and continue at the unzip step.

## Replaying earlier measurements

**Migration for scripts.** The earlier no-flag export produced `long/`. Use `--long` to reproduce it. Every previous explicit switch is still accepted. Only `--focus8` is listed as an alternative in ordinary help. The long-context launchers in this table use a single flag at a time.

For example, to reconstruct the 40-turn comparison under `~/qwen35/return91`, use the following command with a new output path.

```sh
python3 -SB scripts/export_long.py ../return91.zip --return91
```

| Flag | Directory | What this build isolates |
|---|---|---|
| `--long` | `long/` | [Paper 05](../context/README.md), the original 131,072-token BF16 service. |
| `--extended` | `extended/` | [Longer context](../context/CHAT.md), the 262,144-token INT8 experiment. |
| `--focus` | `focus/` | [File edits and repeated questions](CHAT.md) with BF16. This produced the 2.28 s late edit and 151 tok/s writing results. |
| `--focus8` | `focus8/` | [File questions with an INT8 cache](README.md#what-to-expect-in-the-file-client). |
| `--focus-edit` | `focus-edit/` | [Verified source proposals](SOURCE-EDITS.md) with neural fallback. |
| `--focus-name` | `focus-name/` | [Paper 07](START-NAME.md), a reply that starts with a function name. |
| `--focus-pair` | `focus-pair/` | [Two file paths](TWO-CHATS.md) on one BF16 worker. |
| `--focus-fast` | `focus-fast/` | [Seven or thirteen source proposals](FAST.md) while keeping two file paths active. |
| `--focus-ready` | `focus-ready/` | [Overlapping prefill with typing](PRELOAD.md), including the 90 ms wait after Enter. |
| `--laststep` | `laststep/` | [Default worker](LASTSTEP.md), refresh through the final prefill chunk at a 0.88 memory fraction. |
| `--pool90` | `pool90/` | [Larger pool](POOL90.md), the earlier refresh rule with a 0.90 memory fraction. |
| `--prior90` | `prior90/` | [Paper 09](PRIOR90.md), select a checkpoint before the trailing chat marker. |
| `--return91` | `return91/` | [Two growing conversations](RETURN91.md) with a smaller attention buffer at a 0.91 memory fraction. Only 422 MiB remained free in the recorded run. |
| `--turn91` | `turn91/` | [Additional checkpoint requests](TURN91.md) on that same memory budget. One writing reply changed. |
| `--projects` | `projects/` | [Three file revisions](PROJECTS.md) with four proposals and configurable checkpoint placement. |
| `--projects-during` | `projects-during/` | [Priority during prefill](PROTOCOL.md#refreshing-checkpoints-during-prefill) with [the extra client option](DURING.md) `--checkpoints during`. |

These names describe measured configurations. A later experiment may change the memory budget, prompt or output scores. For matched comparisons, use the [worker manifests](snapshots/manifests.json) and the individual study’s protocol.

## Separate measurements

The **203 tok/s** chat result comes from [Stride](../rtx3060/qwen35/stride/README.md#ordinary-chat) with four proposals. The **553 tok/s** edit result comes from the [in-process editor](../lookup/WIDE.md#all-64-functions) with the checkpoint’s original output layer and 15 weighted lookup proposals. Neither rate is a guarantee for the long-context CLI.

The complete [offline kit](../README.md#reproduce-the-results) contains the measured client builds, source, papers and checksums. The two [file ordering](ORDER.md) and [page copy](PAGE_COPY.md) tools also have independent instructions.
