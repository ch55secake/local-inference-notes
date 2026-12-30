# How the follow-up was measured

These tests use a single warm streaming client on Rake, with no network hop to the laptop in the timing. The primary model is the original [4-bit Qwen3-4B-Instruct-2507](https://huggingface.co/RedHatAI/Qwen3-4B-Instruct-2507-quantized.w4a16). [Pinned revisions](models.json) document both it and the [EAGLE-3 checkpoint](https://huggingface.co/taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3). The two stock drafting methods are described in the [vLLM EAGLE documentation](https://docs.vllm.ai/en/stable/features/speculative_decoding/eagle/) and the installed vLLM 0.36.0 source. No external inference service is involved.

## Timing

Each request uses temperature zero and returns its full reply. Elapsed time starts immediately before posting to the loopback server, after the TCP connection is open. It ends with the stream's completion marker. Reported suite time sums those intervals, excluding startup, health checks, warm-up, script setup and gaps between requests. A separate [table of numeric engine diagnostics](results/engine-facts.csv) records loading and initialization. Those stages can take much longer than an individual request.

The median decode rate is the median of the per-request rates. Each rate divides the tokens arriving **after** the first bundle by the time from that first bundle through the last token-bearing event. The effective rate instead divides every generated token by total suite time. For short tasks with expensive input processing, the effective rate is often much lower. An event can deliver several accepted tokens. Event counts describe the observed stream and do not independently reconstruct internal GPU steps.

The test server runs one GPU, seed 17, a 4,096-token window, four sequence slots, a maximum batch of 8,192 tokens and interactivity mode. The speed trials disable prefix caching. The older lean edit comparison enabled it, with zero reported cache hits. There is no prior-answer corpus. The warm-up requests use synthetic inputs, never one of the coding tasks. A [host-load sample](load.csv) covers each group. CPU and SSD loads from other work varied throughout. The GPU memory and temperature maxima there cover the whole run. This is an observational test on a shared machine.

## Workloads

* [Six new functions](new_code.py) and [six additional requests](writing.py) retain the earlier 384 and 1,536 output-token caps respectively. The previous study found that the duration parser kept rewriting its answer, or ended early with a bad example. The 11-case timing excludes only that fifth request of the second set. This choice was made after looking at the original study and before the follow-up. The [sweep](speed-sweep.csv) also gives all 12 cases for each setting.
* [Six short edits](edits.py) plus [six longer edits](fresh.json) ask for full, revised snippets. They use limits of 240 and 1,024 tokens. The exact edit check compares a parsed Python syntax tree to the specified replacement after removing an optional code fence. Separately, a byte comparison asks whether the fast configuration reproduced a reference reply. The reference itself makes a typo on one of the longer edits. Identical responses can still be wrong.
* [Six new Python tasks](holdout.py) and [six Rust and TypeScript tasks](mixed.py) form a separate check. The 640-token cap applies to each task. No case is removed. They were frozen before using their outputs for any comparison. A [further six source edits](transfer.json) cover renaming, values, deletion and insertion. Each uses a 1,024-token cap. All prompts are bundled with the traces.
* No model-generated code was executed. Matching output is evidence of consistency on those prompts. It does not establish correctness for arbitrary software or an agent-level speedup. Small numerical differences with different verification batch shapes can change greedy output.

## Draft-only compression

[pack_draft.py](pack_draft.py) uses CPU arithmetic to compress the small model that proposes new tokens. It fits a scale for each group of weights using a search over clipping levels. The error measure is squared weight reconstruction error. The implementation packs signed codes into offset 32-bit words and checks each packed group by decoding the words. It calibrates on weights alone. The primary model files are unchanged.

The original draft is 436,899,680 bytes. The group-of-128 INT4 variant is 112,959,272 bytes. The [recorded packing diagnostics](results/pack-facts.json) include individual errors and file sizes. The grouped scales and non-quantized tensors account for part of the remaining footprint. vLLM reported 144 Marlin linear operations on the verifier and six on the compressed draft. The separate [output-projection experiment](pack_head.py) changes a copy of the verifier and is excluded from the unchanged-model conclusions.

## Edit proposals

The built-in lookup method finds a previous occurrence of the latest tokens, then offers the following tokens as candidates. Looking for a single token as a fallback helps restart after an edit. A longer proposal gets more work done if the next stretch of code is unchanged, while incorrect guesses still cost time to verify.

The optional [Triton implementation](rake_align.py) scores possible continuation positions within the current request's prompt. It compares the most recent generated tokens against the preceding source tokens at each position. Nearby matches receive more weight and the candidate with the highest total wins. This lets matching evidence from before a small substitution survive. A second version also permits an insertion or deletion of up to two tokens, with a penalty. The plugin passes its proposals to vLLM's normal verification process. It never reads the expected answer, a different request's prompt or the edit scorer.

The [plugin launcher](align_env.sh) scopes registration to its server process and children. The two GPU kernels were [checked against a CPU implementation](check_alignment.py) on [192 synthetic rows at two proposal lengths](results/align-both.txt). This covers shuffled request slots, empty outputs, inactive rows, source-length boundaries and different inserted or deleted tokens. The interface is experimental and tied to vLLM 0.36.0.
