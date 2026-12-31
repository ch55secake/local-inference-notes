"""Compare read cost for a BF16 cache and two equal-sized INT8 page layouts."""

import torch
from cache_layout import PAGE, unpack
from launch_trial import QUERIES, compare, run
from rake_swift.tiles import configure, private
from rake_swift.wide import verify
from vllm.v1.kv_cache_interface import KVQuantMode


def pack(cache, table):
    nb = cache.shape[0] // 2
    if nb * 2 != cache.shape[0]:
        raise ValueError("Expected pairs of BF16 pages")
    # Restore the logical order, then shuffle pairs for the 1152-token pages.
    perm = torch.randperm(nb, device="cuda", dtype=torch.int32)
    lookup = perm.argsort()
    ids = table.long().view(nb, 2).index_select(0, lookup).flatten()
    paired = cache.index_select(0, ids).view(nb, 2, 4, 576, 512).transpose(1, 2)
    rows = paired.reshape(nb, 4, PAGE, 512).transpose(1, 2)

    def make(split):
        store = torch.empty((nb, 4, PAGE, 520), device="cuda", dtype=torch.int8)
        views = unpack(store, split)
        for src, dst, scale in zip(
            rows.split(256, dim=-1), views[:2], views[2:], strict=True
        ):
            src = src.float()
            scale.copy_(src.abs().amax(dim=-1).clamp_min(1e-8) / 127)
            dst[..., :256].copy_((src / scale[..., None]).round().clamp(-127, 127))
        return views

    a, b = make(False), make(True)
    for left, right in zip(a, b, strict=True):
        if not torch.equal(left[..., :256] if left.ndim == 4 else left, right):
            raise ValueError("Different INT8 values across layouts")
    return a, b, perm.view(1, -1)


def main():
    saved = None

    def measure(opts, rng, cache):
        nonlocal saved
        if saved is None:
            saved = pack(cache, opts["block_table"])
        inline, planes, table = saved

        def variants(length):
            yield "present", verify, 16
            for label, views in (("inline", inline), ("planes", planes)):
                for rows in (16, 32) if length <= 4 else (32,):
                    for tile in (32, 64):
                        call = private(configure(rows, tile, 4, 2), MAX_3D_QUERY_LEN=9)

                        def execute(call=call, views=views, **args):
                            # The timing driver also supplies k and v. Replace
                            # both BF16 tensors before applying INT8 scales.
                            k, v, ks, vs = views
                            args.update(
                                k=k,
                                v=v,
                                k_scale_cache=ks,
                                v_scale_cache=vs,
                                kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
                                block_table=table,
                            )
                            return call(**args)

                        for segments in (16, 32, 64):
                            yield (
                                f"{label}-{rows}-{tile}-4-2-{segments}",
                                execute,
                                segments,
                            )

        result = compare(opts, rng, testing=variants)
        return result

    run(QUERIES, 48, 16, 6, measure)


if __name__ == "__main__":
    main()
