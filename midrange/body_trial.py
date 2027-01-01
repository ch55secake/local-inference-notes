"""Check whether an index of signatures helps retrieve a call inside a body."""

import ast

import index_trial
import pack_context
import source_trials


def body_question(path, text, name):
    (node,) = [
        f
        for f in ast.parse(text).body
        if isinstance(f, ast.FunctionDef) and f.name == name
    ]
    # The name ends before the call's opening parenthesis. In f().g(), f
    # is first. In f(g()), f is also first, irrespective of evaluation order.
    calls = [
        v.func for stmt in node.body for v in ast.walk(stmt) if isinstance(v, ast.Call)
    ]
    if not calls:
        return
    first = min(calls, key=lambda v: (v.end_lineno, v.end_col_offset))
    if not isinstance(first, (ast.Name, ast.Attribute)):
        raise TypeError(f"Expected a named call in {path} {name}")
    answer = first.id if isinstance(first, ast.Name) else first.attr
    prompt = (
        f"In {path}, look inside the body of the top-level Python function {name}. "
        "Which function or method call has the first opening parenthesis in source "
        "order? Ignore the definition and its parameters. Return only the called "
        "name, without the object, module, quotes or parentheses."
    )
    return prompt, answer


def plan(files):
    for band, (size, tasks) in enumerate(index_trial.questions(files)):
        queries = [("open", "", "", "Reply only with OK.", "OK")]
        for kind, (path, name) in tasks:
            pair = body_question(path, files[path], name)
            if pair:
                queries.append((kind, path, name, *pair))
        if len(queries) != (23, 25, 25)[band]:
            raise ValueError("Expected 70 functions with calls")
        original = source_trials.archive(size, files)
        for position in ("none", "end") if band == 1 else ("end", "none"):
            group = f"body-{size}-{position}"
            archive = pack_context.render(
                source_trials.FILES[str(size)],
                [],
                files.__getitem__,
                index=position,
                header=original.split("\n=== ", 1)[0],
            )
            if position == "none" and archive != original:
                raise ValueError("Body questions need the original archive")
            for turn, (kind, path, name, prompt, want) in enumerate(queries):
                yield (
                    {
                        "case": f"{group}-{turn}",
                        "size": size,
                        "slot": band,
                        "turn": turn,
                        "role": "query",
                        "path": path,
                        "subject": name,
                        "group": group,
                        "position": position,
                        "subset": kind,
                        "raw": False,
                        "preload": False,
                    },
                    archive,
                    prompt,
                    want,
                )


if __name__ == "__main__":
    index_trial.run(plan, __doc__)
