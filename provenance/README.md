# From the serving host to Git

The code for the two chat directories was copied using a list of regular files on 30 December 2026. All 23 base files and all 22 files in the optional directory agreed byte for byte with the local sources or their generated counterparts. [Installed file hashes](installed.json) record that comparison before anonymization.

The [base directory](../rtx3060/qwen35/warm/install/) is the source for [the optional client builder](../rtx3060/qwen35/stride/addon.py). The standalone output shares no Git history or private state with a running server. The builder emits a fresh checksum manifest. Login instructions and one launcher error now use a generic account. As a result the base README and launcher, optional README and launcher, and generated manifest have different hashes. The executable logic is unchanged.

The experimental directories use the earlier measurement bundles as inclusion lists, plus the later vocabulary comparison. We retained synthetic prompts, model replies, telemetry, scripts, run settings, environment versions and reports. Local account names, temporary installation paths and host administration details were removed. In old command records, `$HOME/qwen3` and `$MODEL_STAGE` stand for the original working and staging directories. The original input and output strings in the measurements are unchanged.

No checkpoint, model cache, server credential, live endpoint, user conversation archive or virtual environment is required for the offline replay. Some recorded model answers contain incorrect information. Treat all replies as untrusted text.

See [the token index credits](../rtx3060/qwen35/warm/SOURCES.md) for the English list, derived from wordfreq. Upstream models and dependencies have their own terms.
