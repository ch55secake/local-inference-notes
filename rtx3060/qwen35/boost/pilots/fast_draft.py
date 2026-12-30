"""Reduce the cost of proposing tokens on a single GPU with vLLM 0.36.0.

Read two contiguous views of the common output matrix for MTP. The target
keeps its own compute_logits and checks the whole vocabulary. Use full-width
draft scores so vLLM's rejection sampler sees the distribution actually used.
The separate RAKE_HEAD_BITS experiment also changes the main model's precision.
"""

import os
from types import MethodType

import shared_mtp


def register():
    shared_mtp.register()
    if os.environ.get("RAKE_CHOICE") == "1":
        import on_demand

        on_demand.install()
    from vllm.v1.worker.gpu.spec_decode.mtp import speculator

    original = speculator.load_eagle_model
    if getattr(original, "_rake_short", False):
        return
    rows = int(os.environ["RAKE_DRAFT_ROWS"])
    bits = int(os.environ.get("RAKE_DRAFT_BITS", "16"))
    if bits not in (4, 8, 16) or (rows == 0 and bits != 16):
        raise ValueError("Unexpected draft precision")
    rescore = int(os.environ.get("RAKE_RESCORE", "0"))
    if rescore not in (0, 64, 128, 256) or (rescore and bits == 16):
        raise ValueError("Rescoring requires a compact draft head.")
    head_bits = int(os.environ.get("RAKE_HEAD_BITS", "16"))
    if head_bits not in (4, 8, 16) or (head_bits != 16 and (rescore or bits == 16)):
        raise ValueError("Use a separate compact draft without rescoring")
    if rows == 0:
        return
    if rows not in {k * 1024 for k in (4, 8, 12, 16, 24, 32, 48, 64, 96, 128)}:
        raise ValueError("Unexpected number of proposal rows")
    tail = 248032

    def load(target_model, vllm_config):
        import torch
        from torch.nn import functional as F

        if probe := os.environ.get("RAKE_PROBE"):
            import overlap

            overlap.enable(probe)
        target_logits = target_model.compute_logits
        draft = original(target_model, vllm_config)
        spec = vllm_config.speculative_config
        processor = draft.logits_processor
        if (
            target_model is draft
            or spec.rejection_sample_method not in ("standard", "block", "fly")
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

        compact = None
        if bits != 16:
            import draft_marlin

            with torch.no_grad():
                compact = draft_marlin.build(draft.lm_head.weight, rows, bits)

        fc_bits = int(os.environ.get("RAKE_FC", "16"))
        if fc_bits != 16:
            import draft_marlin

            fc = draft.model.fc
            if (
                tuple(fc.weight.shape) not in ((4096, 8192), (2560, 5120))
                or fc.bias is not None
                or fc.return_bias
            ):
                raise RuntimeError("Unexpected MTP projection")
            with torch.no_grad():
                project_fc = draft_marlin.build(fc.weight, fc.weight.size(0), fc_bits)

            class DraftProjection:
                def apply(self, layer, x, bias=None):
                    if bias is not None:
                        raise RuntimeError("Unexpected MTP projection bias")
                    return project_fc(x)

            fc.quant_method = DraftProjection()
            fc.register_parameter("weight", None)

        special_copy = None
        if head_bits != 16:
            special_copy = draft_marlin.experimental_head(
                target_model, draft, head_bits, tail
            )

        def project(self, hidden_states, spec_step_idx=0):
            weight = self.lm_head.weight if special_copy is None else special_copy
            if hidden_states.dtype != weight.dtype:
                raise RuntimeError("Draft projection dtype mismatch")
            prefix = (
                F.linear(hidden_states, weight[:rows])
                if compact is None
                else compact(hidden_states)
            )
            if rescore:
                # The low-bit result is only a candidate selector. Recompute
                # these dot products from the original matrix for the draft.
                ids = torch.topk(prefix, rescore, dim=-1, sorted=False).indices
                vectors = weight.index_select(0, ids.reshape(-1))
                accurate = torch.bmm(
                    vectors.view(-1, rescore, weight.shape[1]),
                    hidden_states.reshape(-1, weight.shape[1], 1),
                ).reshape_as(ids)
                prefix = prefix.new_full(prefix.shape, -1e4).scatter_(-1, ids, accurate)
            special = F.linear(
                hidden_states, weight[tail:] if special_copy is None else special_copy
            )
            # Keep even fully masked sub-blocks finite during reductions.
            # exp(-10000) is zero at the temperatures in this experiment.
            gap = prefix.new_full((*prefix.shape[:-1], tail - rows), -1e4)
            return torch.cat((prefix, gap, special), dim=-1)

        draft.compute_logits = MethodType(project, draft)
        if target_model.compute_logits != target_logits:
            raise RuntimeError("Target projection changed")
        print(
            f"Rake draft projects [0,{rows}) plus [{tail},248320). "
            f"Full vocabulary target W{head_bits}, {spec.draft_sample_method}, "
            f"{spec.rejection_sample_method} verification. "
            f"Rescore {rescore}.",
            flush=True,
        )
        return draft

    load._rake_shared = True
    load._rake_short = True
    speculator.load_eagle_model = load
