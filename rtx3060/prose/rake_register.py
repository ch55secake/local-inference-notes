"""Register a request-local drafting method in a private vLLM process."""


def register():
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        register_speculative_method,
    )

    register_speculative_method("aligned", "rake_align.AlignedConfig")
    register_speculative_method("aligned_gap", "rake_align.GapConfig")
