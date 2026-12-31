"""Keep reference files separate from a single edit request."""

import re


def marked(tail):
    name = re.match(r"\s*(?:async\s+)?def\s+([^\W\d]\w*)\s*\(", tail)
    subject = f"the function {name[1]}" if name else "the function below"
    return (
        "The reference files end here.\n\n"
        f"Edit only {subject} in this request. Use the reference files only as background.\n"
        "The target function and requested change follow.\n\n" + tail
    )


def arrange(background, tail, mode):
    """The two-message option keeps file contents at user privilege."""
    if mode in ("marked", "both"):
        tail = marked(tail)
    if mode in ("separate", "both"):
        content = [background, tail]
    elif mode in ("plain", "marked"):
        content = [background + tail]
    elif mode == "solo":
        content = [tail]
    else:
        raise ValueError(mode)
    return [{"role": "user", "content": text} for text in content], tail


def unfence(text):
    """Remove only a complete outer Python or unlabelled Markdown fence."""
    body = text.strip()
    match = re.fullmatch(r"```(?:python|py)?\n(.*)\n```", body, flags=re.DOTALL)
    return match[1].strip() if match else body


def function_only(source, answer, reason):
    """Validate the envelope, never execute code or claim semantic correctness."""
    import ast

    if reason != "stop":
        raise ValueError("The suggestion was incomplete.")

    def name(code):
        try:
            module = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError) as exc:
            raise ValueError("Could not parse a Python function.") from exc
        if len(module.body) != 1 or not isinstance(
            module.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            raise ValueError("Expected exactly one top-level Python function.")
        return module.body[0].name

    body = unfence(answer)
    if name(source.strip("\r\n")) != name(body):
        raise ValueError("The suggestion names a different function.")
    return body
