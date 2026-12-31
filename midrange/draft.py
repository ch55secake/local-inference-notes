"""Restrict attention reads for short MTP calls while preserving full target reads."""

from copy import copy

from .mixed import MixedBackend, MixedImpl
from .pages import recent
from .tail import attend_tail, eligible

DRAFT = "mtp.layers.0.self_attn.attn"
WINDOW = 4096
PREFILL_TAIL = False
RECENT_PAGES = 0


class DraftImpl(MixedImpl):
    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        name = layer.layer_name
        if not hasattr(self, "_midrange_layer"):
            self._midrange_layer = name
            print(
                "Midrange attention",
                name,
                "window",
                (
                    f"first and last {RECENT_PAGES} pages"
                    if RECENT_PAGES
                    else WINDOW or "full"
                )
                if name == DRAFT
                else "full",
                flush=True,
            )
        if name != self._midrange_layer:
            raise ValueError("Unexpected shared attention implementation")
        impl = self
        if name == DRAFT and PREFILL_TAIL and eligible(attn_metadata, query):
            if output_scale is not None or output_block_scale is not None:
                raise ValueError("Unexpected output scaling")
            if not hasattr(self, "_midrange_tail"):
                self._midrange_tail = True
                print(
                    "MTP prefill output restricted to the last 16 queries", flush=True
                )
            return attend_tail(
                self, layer, query, key, value, kv_cache, attn_metadata, output
            )
        if (
            name == DRAFT
            and (WINDOW or RECENT_PAGES)
            and attn_metadata is not None
            and attn_metadata.max_query_len <= 9
        ):
            if self.sliding_window != (-1, -1):
                raise ValueError("Unexpected window on draft layer")
            if RECENT_PAGES:
                attn_metadata = recent(attn_metadata, kv_cache.shape[2], RECENT_PAGES)
            else:
                impl = copy(self)
                impl.sliding_window = (WINDOW - 1, 0)
        return MixedImpl.forward(
            impl,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
        )


class DraftBackend(MixedBackend):
    @staticmethod
    def get_impl_cls():
        return DraftImpl
