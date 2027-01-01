"""Private one-stream MTP experiment for eager, long prefill groups only.

The target and all drafter cache writes run as before. The one MTP layer
feeds the sampler only at the last accepted row. Keep sixteen suffix rows
after attention, including all possible rejections on this worker.
"""

from functools import wraps
from pathlib import Path
from threading import local

STATE = local()
TAIL = 16
ACTION = ".mtp-rows"


def select(root, sequence, mode):
    if (
        type(sequence) is not int
        or sequence < 1
        or mode not in ("full", "tail", "audit")
    ):
        raise ValueError("Unknown MTP trial setting")
    (root / ACTION).write_text(f"{sequence} {mode}\n")


def begin(count):
    """Called by the MTP backend only where attend_tail already applies."""
    if getattr(STATE, "pending", None):
        raise RuntimeError("MTP output calls did not consume the previous group")
    setting = Path(__file__).resolve().parents[2] / ACTION
    if not setting.exists():
        return
    sequence, mode = setting.read_text().split()
    if int(sequence) < 1 or mode not in ("full", "tail", "audit") or count <= 128:
        raise ValueError("Unexpected MTP row request")
    STATE.pending = (int(sequence), mode, count, "projection")


def shorten(forward, stage):
    @wraps(forward)
    def run(x, *args, **kw):
        if x.shape[0] <= 128:
            return forward(x, *args, **kw)
        active = getattr(STATE, "pending", None)
        if active is None:
            return forward(x, *args, **kw)
        serial, mode, n, part = active
        if part != stage or x.ndim != 2 or x.shape[0] != n or args or kw:
            raise RuntimeError(f"Unexpected long MTP call at {stage}")
        STATE.pending = (serial, mode, n, "mlp") if stage == "projection" else None
        relative = maximum = 0.0
        if mode != "tail":
            result = forward(x)
        if mode != "full":
            short = forward(x[-TAIL:])
            if stage == "projection" and (
                not isinstance(short, tuple) or short[1] is not None
            ):
                raise RuntimeError("Expected an output projection without bias")
            last = short[0] if stage == "projection" else short
            if tuple(last.shape) != (TAIL, 2560):
                raise ValueError("Unexpected MTP output shape")
            if mode == "audit":
                baseline = result[0] if stage == "projection" else result
                gold = baseline[-TAIL:].float()
                err = last.float() - gold
                maximum = err.abs().max().item()
                relative = (err.norm() / gold.norm().clamp_min(1e-12)).item()
                if not (0 <= relative < 0.025 and 0 <= maximum < float("inf")):
                    raise RuntimeError("Large MTP suffix discrepancy")
            else:
                full = last.new_zeros((n, 2560))
                full[-TAIL:].copy_(last)
                result = (full, None) if stage == "projection" else full
        print("MTP row test", serial, mode, stage, n, relative, maximum, flush=True)
        return result

    return run


def install(draft):
    layers = draft.model.layers
    if len(layers) != 1 or layers[0].use_attn_reduce_scatter_for_moe:
        raise ValueError("Expected one dense MTP layer")
    layer = layers[0]
    output = layer.self_attn.o_proj
    if output.tp_size != 1:
        raise ValueError("Expected single-GPU MTP")
    output.forward = shorten(output.forward, "projection")
    layer.mlp.forward = shorten(layer.mlp.forward, "mlp")
