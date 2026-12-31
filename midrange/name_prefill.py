"""Opt in to tokenizing a continued 'def name' answer in reusable pieces."""

import re
from functools import wraps

DECLARATION = re.compile(r"(?:async[ \t]+)?def[ \t]+[^\W\d]\w*")


def named(turns, options):
    if (
        options.get("continue_final_message") is not True
        or options.get("add_generation_prompt") is not False
        or [t.get("role") for t in turns] != ["user", "user", "assistant"]
    ):
        return False
    value = turns[-1].get("content")
    if (
        isinstance(value, list)
        and len(value) == 1
        and isinstance(value[0], dict)
        and value[0].get("type") == "text"
    ):
        value = value[0].get("text")
    return isinstance(value, str) and DECLARATION.fullmatch(value) is not None


def extend(check):
    @wraps(check)
    def test(turns, options):
        if check(turns, options):
            return True
        if not named(turns, options):
            return False
        # Only the opt-in predicate receives this copy. Rendering has already
        # finished with the original options and never sees these values.
        filtered = {
            **options,
            "continue_final_message": False,
            "add_generation_prompt": True,
        }
        return check(turns, filtered)

    return test


def register():
    from . import text_blocks

    ordinary = text_blocks.eligible
    predicate = extend(ordinary)

    @wraps(ordinary)
    def observe(turns, options):
        ok = predicate(turns, options)
        if (
            ok
            and options.get("continue_final_message")
            and not getattr(observe, "_reported", False)
        ):
            print("Name continuation eligible for text reuse", flush=True)
            observe._reported = True
        return ok

    text_blocks.eligible = observe
