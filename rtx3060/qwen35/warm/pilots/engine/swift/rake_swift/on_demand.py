"""Select vLLM's built-in FLy verifier only on explicitly marked text requests.

The server starts in block verification mode. Scope this plugin to a single
pinned vLLM release. For every mixed batch fall back to block verification.
Never relax a greedy, constrained or unmarked request.
"""

import copy
import inspect
import os
from functools import wraps
from importlib.metadata import version


def eligible(params):
    return (
        (params.extra_args or {}).get("rake_quick") == 1
        and params.temperature >= 0.01
        and params.n == 1
        and params.top_p in (1, 0.8, 0.95)
        and params.top_k in (-1, 0, 20, 40)
        and params.min_p == 0
        and not params.watermarking
        and params.logprobs is None
        and params.prompt_logprobs is None
        and params.structured_outputs is None
        and not params.allowed_token_ids
        and not params.bad_words
        and not params.logit_bias
        and params.presence_penalty in (0.0, 0.5, 0.7, 1.0, 1.5)
        and params.frequency_penalty == 0.0
        and params.repetition_penalty in (1.0, 1.04, 1.06, 1.08, 1.12)
    )


def install():
    if version("vllm") != "0.36.0":
        raise RuntimeError("The per-request verifier requires vLLM 0.36.0.")
    from vllm.v1.worker.gpu.sample.states import SamplingStates
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    add = SamplingStates.add_request
    verify = RejectionSampler._verify
    if getattr(verify, "_rake_choice", False):
        return
    if list(inspect.signature(verify).parameters)[7] != "idx_mapping_np" or list(
        inspect.signature(add).parameters
    ) != ["self", "req_idx", "sampling_params"]:
        raise RuntimeError("Unknown sampling interface.")

    @wraps(add)
    def register_request(self, req_idx, sampling_params):
        # Slots are reused. Always revoke any previous request's choice first.
        if not hasattr(self, "_rake_choices"):
            self._rake_choices = [False] * self.max_num_reqs
        self._rake_choices[req_idx] = False
        result = add(self, req_idx, sampling_params)
        self._rake_choices[req_idx] = eligible(sampling_params)
        return result

    @wraps(verify)
    def choose(self, *args, **kwargs):
        indices = args[6] if len(args) >= 7 else kwargs.get("idx_mapping_np")
        flags = getattr(self.sampler.sampling_states, "_rake_choices", None)
        if (
            self.use_block_verification
            and self.num_speculative_steps >= 2
            and self.watermark_key is None
            and not self.enable_adaptive_verification
            and flags is not None
            and indices is not None
            and len(indices) == 1
            and 0 <= int(indices[0]) < len(flags)
            and flags[int(indices[0])]
        ):
            # Never mutate the live verifier or its parameters. This temporary
            # view reads the same tensors and changes only the two selectors.
            relaxed = copy.copy(self)
            relaxed.use_block_verification = False
            relaxed.fly_window_size = int(os.environ.get("P_WINDOW", "1"))
            relaxed.fly_entropy_threshold = float(os.environ.get("P_GATE", "0.3"))
            if not getattr(self, "_rake_announced", False):
                self._rake_announced = True
                print(
                    "Rake quick mode active on a sampled request. FLy is lossy.",
                    flush=True,
                )
            return verify(relaxed, *args, **kwargs)
        return verify(self, *args, **kwargs)

    choose._rake_choice = True
    SamplingStates.add_request = register_request
    RejectionSampler._verify = choose
