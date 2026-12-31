"""Race the wider verification groups with identical queries and cache contents.

Run from the 13-proposal BF16 worker. The packed INT8 view is produced once
from the same random BF16 tensor and used only for the INT8 timing branches.
"""

from cache_trial import pack
from launch_trial import compare, run
from rake_swift.tiles import configure, private
from rake_swift.wide import verify
from vllm.v1.kv_cache_interface import KVQuantMode

QUERIES = (8, 10, 12, 14)
TILES = (
    (32, 32, 4, 2),
    (32, 64, 4, 2),
    (64, 32, 4, 2),
    (64, 32, 8, 2),
    (64, 64, 4, 2),
    (64, 64, 4, 1),
)


def main():
    saved = None

    def measure(opts, rng, cache):
        nonlocal saved
        if saved is None:
            inline, _, table = pack(cache, opts["block_table"])
            saved = inline, table
        (k, v, ks, vs), table = saved

        def candidates(length):
            yield "present", verify, 16
            for rows, tile, warps, stages in TILES:
                fn = private(configure(rows, tile, warps, stages), MAX_3D_QUERY_LEN=14)

                def as_int8(fn=fn, **args):
                    args.update(
                        k=k,
                        v=v,
                        k_scale_cache=ks,
                        v_scale_cache=vs,
                        kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
                        block_table=table,
                    )
                    return fn(**args)

                for parts in (16, 32, 64):
                    suffix = f"{rows}-{tile}-{warps}-{stages}-{parts}"
                    yield "bf16-" + suffix, fn, parts
                    yield "int8-" + suffix, as_int8, parts

        return compare(opts, rng, testing=candidates)

    run(QUERIES, 128, 16, 6, measure)


if __name__ == "__main__":
    main()
