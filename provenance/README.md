# From the serving host to Git

The code for the two chat directories was copied using a list of regular files on 30 December 2026. All 23 base files and all 22 files in the optional directory agreed byte for byte with the local sources or their generated counterparts. [Installed file hashes](installed.json) record that comparison before anonymization.

The [base directory](../rtx3060/qwen35/warm/install/) is the source for [the optional client builder](../rtx3060/qwen35/stride/addon.py). The standalone output shares no Git history or private state with a running server. The builder emits a fresh checksum manifest. Login instructions and one launcher error now use a generic account. As a result the base README and launcher, optional README and launcher, and generated manifest have different hashes. The executable logic is unchanged.

The experimental directories use the earlier measurement bundles as inclusion lists, plus the later vocabulary comparison. We retained synthetic prompts, model replies, telemetry, scripts, run settings, environment versions and reports. Local account names, temporary installation paths and host administration details were removed. In old command records, `$HOME/qwen3` and `$MODEL_STAGE` stand for the original working and staging directories. The original input and output strings in the measurements are unchanged.

No checkpoint, model cache, server credential, live endpoint, user conversation archive or virtual environment is required for the offline replay. Some recorded model answers contain incorrect information. Treat all replies as untrusted text.

## Reconstructing the experiments

Checksum manifests identify the files transferred before starting each engine. These manifests cover the application code, fixed prompts, rank lists, and attribution files. They exclude the Python environment, runtime caches and models. Each digest was checked on the Linux host after transfer.

* [First vocabulary study](lists.sha256) contains 15 stage files. Since that run, the current launcher has gained adjustable draft lengths, a terminal interface, and updated resource checks. [The historical patch](first-run.patch) restores the four changed files in an empty, temporary build of the current stage. The additional `terminal.py` was absent in the first study. Keep the updated launcher for live runs. See [the launch notes](../vocabulary/REPLAY.md#live-in-process-engine) for differences in host conditions.
* [Combined study](combined.sha256) contains 22 files, produced by `lookup/stage_lookup.py` with `--sampling`. It adds the lookup and temperature drivers to the single-list study. [The terminal patch](before-copy.patch) restores the measured version of the console before adding the optional `--copy` flag. The proposal selector and GPU kernels have the same hashes in both versions.
* [Parallel draft projection](parallel.sha256) contains 14 files built by `dflash/prepare.py`. The separate GPU-only proposal checkpoint is checked by the fetch tool on the host.
* [Longer copy proposals](wide.sha256) contains eight files built by `lookup/wide.py`. This stage includes the edit client and a streaming check after the last measured request. [The initial attempt](wide-initial.sha256) used a larger width. The [cache check failed](../lookup/wide-initial.txt) before warmup. The flag `--first-attempt` reconstructs that stage.
* [Original output head](original.sha256) contains six files built by `lookup/stage_original.py`. Both token lookup policies run through a single vLLM engine without the Sprint plugin.
* [Within-engine output layer comparison](projection.sha256) contains 17 files built by `projection/stage_targets.py`. The benchmark switches between Sprint and the original method while retaining the same drafter.

Run `python3 -SB scripts/verify.py` from the repository root to rebuild and compare the stages. It uses Git when available to apply the historical patch in a temporary directory. It never starts a staged GPU process.

See [the token index credits](../rtx3060/qwen35/warm/SOURCES.md) for the English list, derived from wordfreq. Upstream models and dependencies have their own terms.
