# Replaying the faster profiles

Rake has the virtual environment and the staged weights. Run these commands in your own prepared working directory on the GPU host.

```bash
cd $HOME/qwen3
bash quick.sh generate demo
```

The foreground server binds to a random loopback port. Wait for startup to complete. Each run writes its own private port and key file. Use the same directory in a second terminal on Rake.

```bash
printf '%s\n' 'Write an iterator that yields batches from a Python generator.' | python3 -ISB ask.py demo
bash stop.sh demo
```

For editing, start `bash quick.sh native demo` after the previous server finishes shutting down. Use `bash quick.sh edit demo` to try the optional alignment plugin. There is one profile per server. Leaving the appropriate one warm avoids loading weights for each request. From a clean Linux environment, follow [the original setup](REPRODUCE.md) to create the virtual environment and stage `q4` and `eagle`. Generate the extra draft once if it is absent.

```bash
umask 077
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -IB pack_draft.py e4
```

Compression runs on the CPU and refuses to overwrite an existing model directory. The collected measurements exclude installation, compression, engine startup and synthetic warm-ups.

### Optional output projection

The optional `bash quick.sh head8 demo` setting needs an additional copy of the verifier. It can change the model's answers. To create it from scratch, use the following command only when `models/q4h8` is absent. It writes about 3.05 GB and leaves the original model intact.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -B pack_head.py q4h8
```

## Running new comparisons

Use the [launcher](quick.sh) with the requested profile and server name. In the second Rake terminal, give each measured suite a fresh run name. For example, after starting `bash quick.sh generate demo`, use the following commands.

```bash
bash coding.sh demo myfunctions new_code writing
bash coding.sh demo mylanguages holdout mixed
bash stop.sh demo
```

For edits, use `bash coding.sh demo myedits edits fresh transfer` with an edit server. For the original speed references, use `bash quick.sh control demo` for the plain 4B model or `bash quick.sh original demo` for the uncompressed draft. Launch one server at a time. File names ending in `.cli` capture the measured launches. Some runs use a different trace name on a still-warm server. For example, `int4d3b` uses the `int4d3` server and `ng15a` uses the `ng15` server.

The tuning runs used the `serve.sh` default memory fraction of 0.78. The `quick.sh` profiles use 0.60. To replay the previous reservation set `RAKE_GPU_FRACTION=0.78` before the launch command. The alignment proposer can also be launched directly with `align_env.sh` and the flags in [the 31-token trial](results/gap31.cli). Replace the model path when using a different working directory.

The optional alignment test runs in the same private Python environment on a free CUDA device. The Python headers must be available to Triton. For a Rake-style scratch installation, use the local header path and cache directories.

```bash
export CPATH="$PWD/headers/usr/include/python3.12:$PWD/headers/usr/include"
export CUDA_HOME="$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$PWD/.venv/bin:$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$PWD/engine-cache/cuda-link:$CUDA_HOME/lib"
export LD_LIBRARY_PATH="$LIBRARY_PATH"
export TRITON_CACHE_DIR="$PWD/engine-cache/triton"
export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1
.venv/bin/python -B check_alignment.py
```

## Checking the saved measurements

The archive includes measurements, prompts, model revisions, scoring logic and run settings. Model files, private endpoint credentials, runtime caches and environments stay out of it. Run these commands from the extracted directory with Python 3.10 or newer. This part needs no GPU or network.

```bash
python3 -SB validate.py
python3 -SB audit_edits.py
python3 -ISB load_report.py
python3 -SB speed_sweep.py > speed-sweep.csv
python3 -SB paired.py qe3b int4d3
python3 -SB paired.py ng31 gap31
python3 -SB paired.py holdold holdfast
python3 -SB paired.py holdoldb holdfastb
python3 -SB paired.py holdplain holdnative
python3 -SB paired.py holdnative holdedit
```

The reports use the following run names. To run the groups in reverse order, pass `mixed holdout` or `transfer fresh edits` to `coding.sh`. The `holdplain` measurements were taken on the same server as `holdbase`, after the language tasks and a short break.

| Server | Traces | Purpose |
|---|---|---|
| `holdbase` | `holdbase`, `holdplain` | Plain 4B on language tasks and edits, respectively |
| `holdold` | `holdold`, `holdoldb` | Original EAGLE-3 in both language orders |
| `holdfast` | `holdfast`, `holdfastb`, `holdcal` | Compressed EAGLE-3 in both language orders and on the original Python prompts |
| `holdnative` | `holdnative`, `holdnativeb` | Built-in lookup, original and reversed suite order |
| `holdedit` | `holdedit`, `holdeditb` | Gap-aware alignment, original and reversed suite order |
| `holdheadb` | `holdheadb` | Optional changed verifier in reverse order with 60% memory setting |
| `head8d3` | `head8d3`, `holdhead` | Optional changed verifier with 78% memory setting |
| `int4d3` | `int4d3`, `int4d3b` | Three-token INT4 draft with the original verifier |
| `int4d4`, `int4d5`, `smallgroup` | Same as server names | Different draft lengths or smaller quantization groups |
| `ng15`, `ng31` | `ng15a`, `ng31` | Native prompt search at 15 and 31 tokens |
| `al31` | `al31`, `al31b` | Source alignment without gaps |
| `gap31`, `gap47` | `gap31`, `gap31b`, `gap47` | Alignment allowing small gaps |

The [full table](speed-sweep.csv) includes one row per run, reference and workload. The `_matched` rows keep only requests that returned the same full text as their own reference. The subset can differ across pairs. Check `n`, `same_as_reference` and the total token counts before comparing elapsed times.
