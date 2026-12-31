# File client sources

The [Qwen checkpoint, vLLM implementation and English draft vocabulary](../rtx3060/qwen35/warm/SOURCES.md) are shared with the short-context experiments. The client ZIP includes that document as `SOURCES.md`. It includes an index of token IDs and omits the model weights.

The separate `output8` experiment builds a second draft vocabulary from the [HyperQwen list](../vocabulary/vendor/README.md) and the English index. See the [conversion](output_rows.py) and the [upstream license](../vocabulary/vendor/LICENSE). The [Focus Fast](FAST.md) client uses the English index.

The [protocol](PROTOCOL.md) identifies the code and evidence for each worker. The [manifest digests](snapshots/manifests.json) refer to the exported `SHA256SUMS` files.
