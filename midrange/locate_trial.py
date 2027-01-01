"""Ask about calls in a function with shorter wording and a verbatim excerpt."""

import ast

import body_trial
import index_trial
import source_trials

MODES = ("original", "short", "excerpt")


def excerpt(path, name, text):
    (definition,) = [
        f
        for f in ast.parse(text).body
        if isinstance(f, ast.FunctionDef) and f.name == name
    ]
    source = ast.get_source_segment(text, definition)
    return f"From {path}\n\n```python\n{source}\n```\n\n"


def plan(files):
    # One fresh namespace per size. Do not replay the same excerpt twice.
    for band, (size, tasks) in enumerate(index_trial.questions(files)):
        group = f"locate-{size}"
        archive = source_trials.archive(size, files)
        sequence = [("open", "", "", "Reply only with OK.", "OK", "open", 0)]
        number = 0
        for subset, (path, name) in tasks:
            check = body_trial.body_question(path, files[path], name)
            if not check:
                continue
            original, want = check
            short = (
                f"In {path}, what is the first call in the body of {name} in "
                "source order? Return only the function or method name without quotes."
            )
            instructions = {
                "original": original,
                "short": short,
                "excerpt": excerpt(path, name, files[path]) + short,
            }
            shift = (band + number) % 3
            number += 1
            for mode in MODES[shift:] + MODES[:shift]:
                sequence.append(
                    (subset, path, name, instructions[mode], want, mode, number)
                )
        for turn, (kind, path, name, prompt, answer, mode, task) in enumerate(sequence):
            yield (
                {
                    "case": f"{group}-{turn}-{mode}",
                    "size": size,
                    "slot": band,
                    "turn": turn,
                    "task": task,
                    "role": "query",
                    "path": path,
                    "subject": name,
                    "group": group,
                    "position": mode,
                    "subset": kind,
                    "raw": False,
                    "preload": False,
                },
                archive,
                prompt,
                answer,
            )


if __name__ == "__main__":
    index_trial.run(plan, __doc__)
