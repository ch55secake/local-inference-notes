"""Reduce the cost of proposing tokens on a single GPU with vLLM 0.36.0.

Read two contiguous views of the common output matrix for MTP. The target
keeps its own compute_logits and checks the whole vocabulary. Use full-width
draft scores so vLLM's rejection sampler sees the distribution actually used.
The 8-bit target projection matches the existing 9B steady profile.
"""

from types import MethodType

from . import draft_marlin, on_demand, shared_mtp


def register():
    shared_mtp.register()
    on_demand.install()
    from vllm.v1.worker.gpu.spec_decode.mtp import speculator

    original = speculator.load_eagle_model
    if getattr(original, "_rake_short", False):
        return
    rows = 48 * 1024
    tail = 248032

    def load(target_model, vllm_config):
        import torch
        from torch.nn import functional as F

        target_logits = target_model.compute_logits
        draft = original(target_model, vllm_config)
        spec = vllm_config.speculative_config
        processor = draft.logits_processor
        if (
            target_model is draft
            or spec.rejection_sample_method != "block"
            or spec.draft_sample_method != "probabilistic"
            or spec.use_local_argmax_reduction
            or processor.org_vocab_size != 248320
            or processor.scale != 1.0
            or processor.soft_cap is not None
            or processor.logits_as_input
            or processor.head_dtype not in (None, draft.lm_head.weight.dtype)
            or getattr(draft.lm_head, "bias", None) is not None
            or draft.lm_head.tp_size != 1
        ):
            raise RuntimeError("Unexpected target, sampler or output layer.")

        fc = draft.model.fc
        if (
            tuple(fc.weight.shape) not in ((4096, 8192), (2560, 5120))
            or fc.bias is not None
            or fc.return_bias
        ):
            raise RuntimeError("Unexpected MTP projection")
        with torch.no_grad():
            compact = draft_marlin.build(draft.lm_head.weight, rows, 4)
            project_fc = draft_marlin.build(fc.weight, fc.weight.size(0), 8)

        class DraftProjection:
            def apply(self, layer, x, bias=None):
                if bias is not None:
                    raise RuntimeError("Unexpected MTP projection bias")
                return project_fc(x)

        fc.quant_method = DraftProjection()
        fc.register_parameter("weight", None)
        special_copy = draft_marlin.experimental_head(target_model, draft, 8, tail)

        def project(self, hidden_states, spec_step_idx=0):
            if hidden_states.dtype != special_copy.dtype:
                raise RuntimeError("Draft projection dtype mismatch")
            prefix = compact(hidden_states)
            special = F.linear(hidden_states, special_copy)
            # Keep even fully masked sub-blocks finite during reductions.
            # exp(-10000) is zero at the temperatures in this experiment.
            gap = prefix.new_full((*prefix.shape[:-1], tail - rows), -1e4)
            return torch.cat((prefix, gap, special), dim=-1)

        draft.compute_logits = MethodType(project, draft)
        if target_model.compute_logits != target_logits:
            raise RuntimeError("Target projection changed")
        print(
            f"Rake draft projects [0,{rows}) plus [{tail},248320). "
            f"Full vocabulary target W8, {spec.draft_sample_method}, "
            f"{spec.rejection_sample_method} verification. "
            "Optional FLy only for marked text requests.",
            flush=True,
        )
        return draft

    load._rake_shared = True
    load._rake_short = True
    speculator.load_eagle_model = load
