"""Switch the proposal source of one private vLLM engine between requests.

An unmodified temperature-zero rejection sampler accepts precisely a prefix
of target argmax decisions. It does not consult draft logits. This is the
only setting in which we substitute the GPU lookup proposals. Never use this
process-local modification for sampling or for concurrent clients.
"""

from contextlib import contextmanager
from types import SimpleNamespace

COPY = ("native", "weighted")


def settings(runner):
    cfg = runner.vllm_config
    spec = cfg.speculative_config
    if (
        spec.num_speculative_tokens != 8
        or spec.rejection_sample_method != "block"
        or spec.draft_sample_method != "probabilistic"
        or runner.pcp_manager is not None
        or runner.adaptive_verification is not None
        or runner.num_speculative_steps != 8
        or not runner.rejection_sampler.use_block_verification
        or runner.rejection_sampler.fly_window_size
    ):
        raise ValueError("Requires the unmodified serial eight-draft block verifier")
    # The lookup kernels require just these sizes and a reference to the same
    # input and accepted output history. Do not modify the live config.
    return SimpleNamespace(
        scheduler_config=cfg.scheduler_config,
        model_config=cfg.model_config,
        speculative_config=SimpleNamespace(
            num_speculative_tokens=8, prompt_lookup_min=1, prompt_lookup_max=5
        ),
    )


def compatible(engine):
    import vllm
    from rake_align import AlignedSpeculator
    from vllm.v1.worker.gpu.spec_decode.ngram.speculator import NgramGPUSpeculator

    if vllm.__version__.split("+")[0] != "0.36.0" or engine.has_unfinished_requests():
        raise RuntimeError("Expected an empty pinned vLLM engine")
    runner = engine.model_executor.driver_worker.worker.model_runner
    cfg = settings(runner)
    native = NgramGPUSpeculator(cfg, runner.device, runner.req_states)
    aligned = AlignedSpeculator(cfg, runner.device, runner.req_states)
    aligned.max_n = 12
    return runner.speculator, {"native": native.propose, "weighted": aligned.propose}


class Select:
    def __init__(self, engine, bank):
        self.engine = engine
        self.bank = bank
        self.target, self.callbacks = compatible(engine)
        self.mode = None
        self.calls = 0

    def apply(self, name, prompt):
        if self.mode is None:
            return self.bank.apply(name, prompt)
        if name != self.mode or not prompt:
            raise ValueError("Inconsistent copy request")
        return 0

    def propose(self, batch, *args, **kw):
        if batch.num_reqs != 1 or kw.get("num_speculative_tokens") not in (0, 8):
            raise RuntimeError("Expected one request and an eight-token proposal")
        self.calls += 1
        return self.callbacks[self.mode](batch, *args, **kw)

    @contextmanager
    def choose(self, name, width, temperature):
        if self.mode is not None or self.engine.has_unfinished_requests():
            raise RuntimeError("A request is already active")
        self.calls = 0
        if name not in COPY:
            if name.removesuffix("+input") not in self.bank.options:
                raise ValueError("Unknown draft vocabulary")
            yield
            return
        if temperature != 0 or width != 8:
            raise ValueError("Copy proposals require greedy eight-draft generation")
        if "propose" in vars(self.target):
            raise RuntimeError("Cannot mask an existing instance override")
        self.mode = name
        self.target.propose = self.propose
        try:
            yield
            if self.calls == 0 or self.engine.has_unfinished_requests():
                raise RuntimeError(
                    "Copy hook did not serve exactly one complete request"
                )
        finally:
            del self.target.propose
            self.mode = None
