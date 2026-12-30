# Token list attribution

[HyperQwen](https://github.com/syv-ai/HyperQwen) by syv-ai distributes [this sorted array of 40,960 integer IDs](https://github.com/syv-ai/HyperQwen/blob/main/qwen3.8/prepare/draft_vocab_ids.json) under the [Apache License 2.0](LICENSE). Its [optimization notes](https://github.com/syv-ai/HyperQwen/blob/main/docs/optimizations.md) describe counting model outputs. The array and license in this directory are unmodified. No model parameters are included.

| File | Upstream Git blob |
|---|---|
| `draft_vocab_ids.json` | `d0069e09dabd05c6b84662cb4ac30210c365269e` |
| `LICENSE` | `d645695673349e3947e8e5ae42332d0ac3164cd7` |

The derived selections in this experiment adapt the list for Qwen3.5 instead of Qwen3.8. Sixteen entries fall in the mandatory tail in this setup. Those rows are removed from the main selection and replaced using the local ranking to keep the projection shape fixed. See the [wordfreq attribution and CC BY-SA 4.0 terms](../../rtx3060/qwen35/warm/SOURCES.md) for the other ranking. Any derived mixed index containing that ranking is shared under the same CC BY-SA 4.0 terms. These terms cover the index only.
