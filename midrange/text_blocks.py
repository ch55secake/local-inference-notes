"""Reuse exact text pieces in a private Qwen3.5 tokenizer on one local server."""

import re
from array import array
from functools import lru_cache, wraps
from hashlib import sha256
from importlib.metadata import version

# SHA-256 of the instantiated Rust backend, including normalization, split
# pattern, added tokens, BPE merges and postprocessor. Fail closed on drift.
BACKEND = "4d765ac5a92a75f240af39f9358a09a140216dce113e57754c91042ef8b9e4e8"
MINIMUM = 16384
PIECE = 8192
LIMIT = 12288
CAPACITY = 96
BREAK = re.compile(r"\n(?=[!-~])")


def blocks(text):
    """End pieces after LF, with a printable non-space ASCII successor.

    NFC cannot compose across LF. No added token touches a newline or
    consumes whitespace. The split pattern can end a punctuation or
    whitespace run with LF, but it cannot join LF to the next visible
    ASCII character. Byte-level BPE acts inside each resulting part.
    """
    parts = []
    start = 0
    while start + LIMIT < len(text):
        m = BREAK.search(text, start + PIECE - 1, start + LIMIT + 1)
        if m is None:
            return None
        parts.append(text[start : m.end()])
        start = m.end()
    parts.append(text[start:])
    return parts


def compatible(tokenizer):
    if version("transformers") != "5.27.1" or version("tokenizers") != "0.23.3":
        return False
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if not backend or getattr(tokenizer, "split_special_tokens", False):
        return False
    return sha256(backend.to_str().encode()).hexdigest() == BACKEND


class Encoder:
    """Hold at most 96 pieces per process. Never cache tensors or completions."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

        @lru_cache(maxsize=CAPACITY)
        def piece(text):
            return array("I", tokenizer.encode(text, add_special_tokens=False))

        self.piece = piece

    def encode(self, text):
        if len(text) < MINIMUM or len(text) > 1024 * 1024:
            return None
        chunks = blocks(text)
        if not chunks:
            return None
        ids = []
        for part in chunks:
            ids.extend(self.piece(part))
        return ids


_ALLOWED = {
    "tools",
    "documents",
    "return_dict",
    "tokenize",
    "add_generation_prompt",
    "continue_final_message",
    "enable_thinking",
    "chat_template",
}


def eligible(turns, opts):
    if (
        not opts.keys() <= _ALLOWED
        or opts.get("tools")
        or opts.get("documents")
        or opts.get("chat_template")
        or opts.get("return_dict", False) is not False
        or opts.get("tokenize", True) is not False
        or opts.get("add_generation_prompt") is not True
        or opts.get("continue_final_message")
        or opts.get("enable_thinking") is not False
    ):
        return False
    total = 0
    for turn in turns:
        if turn.get("role") not in ("user", "assistant", "system"):
            return False
        content = turn.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "text":
                    return False
                total += len(part.get("text") or "")
        else:
            return False
    return total >= MINIMUM


class FileText(str):
    """Carry consent for this request to the later, asynchronous encoding step."""

    __slots__ = ()


def wrap(render):
    @wraps(render)
    def marked(model_config, tokenizer, conversation, **opts):
        requested = opts.pop("rake_cache_text", False)
        raw = render(model_config, tokenizer, conversation, **opts)
        if requested is True and isinstance(raw, str) and eligible(conversation, opts):
            return FileText(raw)
        return raw

    marked._rake_text = True
    return marked


def reuse(tokenize, build):
    # A single private model per process. Never combine tokenizer instances.
    current = None
    enabled = None
    seen = False

    @wraps(tokenize)
    def cached(tokenizer, prompt, params, *, want_offsets=False):
        nonlocal current, enabled, seen
        value = prompt.get("prompt")
        if not isinstance(value, FileText):
            return tokenize(tokenizer, prompt, params, want_offsets=want_offsets)
        text = str(value)
        plain = {**prompt, "prompt": text}
        if (
            not want_offsets
            and not params.return_token_offsets
            and params.truncate_prompt_tokens is None
            and params.pad_prompt_tokens is None
            and not params.add_special_tokens
            and not params.do_lower_case
            and not params.needs_detokenization
            and not plain.get("multi_modal_data")
            and not plain.get("multi_modal_uuids")
        ):
            if current is not tokenizer:
                enabled = Encoder(tokenizer) if compatible(tokenizer) else None
                current = tokenizer
            target = enabled
            if target is not None and target.tokenizer is tokenizer:
                ids = target.encode(text)
                limit = params.max_input_tokens
                if ids is not None and (limit is None or len(ids) <= limit):
                    if not seen:
                        print("Qwen file tokenization cache active", flush=True)
                        seen = True
                    return build(ids, plain)
        return tokenize(tokenizer, plain, params, want_offsets=want_offsets)

    return cached


def register():
    if version("vllm") != "0.36.0":
        raise RuntimeError("Text reuse needs vLLM 0.36.0")
    from vllm.renderers import hf

    if not getattr(hf.safe_apply_chat_template, "_rake_text", False):
        hf.safe_apply_chat_template = wrap(hf.safe_apply_chat_template)
        hf.tokenize_prompt = reuse(
            hf.tokenize_prompt, hf.BaseRenderer._build_tokens_prompt
        )
