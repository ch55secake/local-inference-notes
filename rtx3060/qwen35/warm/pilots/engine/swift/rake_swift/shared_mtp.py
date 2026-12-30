"""Scope Qwen3.5 MTP's temporary vocabulary allocations to one local launch.

vLLM 0.36.0's MTP loader normally creates draft vocabulary layers and loads
their weights, then discards them when it installs the target's own modules.
This single-GPU experiment defers the two slots until that last step. Never
change the target or its checkpoint. Verify the identities before use.
"""

import json
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch


def register():
    if version("vllm") != "0.36.0":
        raise RuntimeError("The shared MTP loader requires vLLM 0.36.0.")
    from vllm.v1.worker.gpu.spec_decode.mtp import speculator

    original = speculator.load_eagle_model
    if getattr(original, "_rake_shared", False):
        return

    def load(target_model, vllm_config):
        import torch
        from vllm.models.qwen3_5.nvidia import mtp
        from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head

        checkpoint = Path(vllm_config.model_config.model).resolve()
        spec = vllm_config.speculative_config
        parallel = vllm_config.parallel_config
        if (
            spec is None
            or Path(spec.draft_model_config.model).resolve() != checkpoint
            or checkpoint.name not in ("q35-9b", "q35-4b")
            or parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or spec.draft_lm_head_quantization is not None
            or vllm_config.lora_config is not None
        ):
            raise RuntimeError("Unexpected configuration for the shared draft")
        names = json.loads((checkpoint / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        vocab = {key for key in names if "embed_tokens" in key or "lm_head" in key}
        width = {"q35-9b": 4096, "q35-4b": 2560}[checkpoint.name]
        expected = {"model.language_model.embed_tokens.weight"}
        if width == 4096:
            expected.add("lm_head.weight")
        if vocab != expected or not any(key.startswith("mtp.") for key in names):
            raise RuntimeError("The draft needs a different vocabulary or is missing.")
        language = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        embedding = language.model.embed_tokens
        head = get_target_lm_head(target_model, language)
        matrices = (embedding.weight, head.weight)
        if any(
            tuple(t.shape) != (248320, width) or t.element_size() != 2 or not t.is_cuda
            for t in matrices
        ):
            raise RuntimeError("Unexpected target embedding or output layer.")
        saved = sum(t.numel() * t.element_size() for t in matrices)
        seen = []

        class Deferred(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                if tuple(args[:2]) != (248320, width):
                    raise RuntimeError("Unexpected draft vocabulary shape")
                seen.append(self)

            def tie_weights(self, input_layer):
                if (
                    width != 2560
                    or len(seen) != 2
                    or input_layer is not seen[0]
                    or self is not seen[1]
                ):
                    raise RuntimeError("Unexpected attempt to tie draft weights")
                # Both placeholders will be bound to the one shared target module.
                return self

            def forward(self, *args, **kwargs):
                raise RuntimeError("Incomplete draft initialization.")

        def skip(self, name):
            return not name.startswith("mtp.")

        # These names are local imports in the NVIDIA Qwen3.5 draft module.
        # Restore them even if the normal loader fails. All MTP-specific
        # tensors still go through vLLM's normal weight loading and processing.
        with (
            patch.object(mtp, "VocabParallelEmbedding", Deferred),
            patch.object(mtp, "ParallelLMHead", Deferred),
            patch.object(mtp.Qwen3_5MTP, "is_unused_checkpoint_weight", skip),
        ):
            draft = original(target_model, vllm_config)
        if (
            len(seen) != 2
            or draft.model.embed_tokens is not embedding
            or draft.lm_head is not head
            or any(isinstance(m, Deferred) for m in draft.modules())
        ):
            raise RuntimeError("vLLM failed to bind the target's vocabulary to MTP.")
        print(
            f"Shared MTP verified both target layers by identity. Avoided {saved} temporary bytes.",
            flush=True,
        )
        return draft

    load._rake_shared = True
    speculator.load_eagle_model = load
