"""Twelve previously unused local functions for the fresh terminal trial."""

import ast
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# The requests are fixed before the first edit call. No changes are applied.
EDITS = (
    (
        "placement",
        "select",
        "Use the error message Invalid checkpoint positions for a bad page budget.",
        "Invalid page budget",
        "Invalid checkpoint positions",
    ),
    (
        "switch_trial",
        "schedule",
        "Change the prefix on the normal path from verified to checked.",
        '"verified"',
        '"checked"',
    ),
    (
        "source_proposals",
        "eligible",
        "Raise the minimum eligible prompt length to 24576 tokens.",
        "16384",
        "24576",
    ),
    (
        "offset_trial",
        "tasks",
        "Rename the case metadata field revision to version. Leave the local variable unchanged.",
        '"revision": revision',
        '"version": revision',
    ),
    (
        "shift_stats",
        "summary",
        "Rename the visits column in the result to requests.",
        '"visits"',
        '"requests"',
    ),
    (
        "board",
        "integrate",
        "Use 0.25 seconds as the default lag.",
        "lag=0.5",
        "lag=0.25",
    ),
    (
        "elapsed",
        "measure",
        "Report cooling_s rounded to three decimal places.",
        "round(paused, 4)",
        "round(paused, 3)",
    ),
    (
        "paths",
        "summary",
        "Use the filename priority.check in place of prior.check.",
        "prior.check",
        "priority.check",
    ),
    (
        "span_trial",
        "tasks",
        "Change the seed used in ask from 751 to 766.",
        "751",
        "766",
    ),
    (
        "shift_trial",
        "design",
        "Make during default to True.",
        "during=False",
        "during=True",
    ),
    (
        "text_blocks",
        "blocks",
        "Return an empty list when the search fails to find a break.",
        "return None",
        "return []",
    ),
    (
        "within",
        "repeat_copy",
        "Increase the generation limit from 256 to 384 tokens.",
        "256,",
        "384,",
    ),
)


def cases(edits=EDITS):
    for module, name, instruction, old, new in edits:
        script = (ROOT / (module + ".py")).read_text()
        (fn,) = [
            x
            for x in ast.parse(script).body
            if isinstance(x, ast.FunctionDef) and x.name == name
        ]
        code = ast.get_source_segment(script, fn)
        if code.count(old) != 1:
            raise ValueError(name)
        result = code.replace(old, new)
        ast.parse(result)
        yield {
            "id": module + "." + name,
            "instruction": instruction,
            "source": code,
            "expected": result,
            "sha256": sha256(code.encode()).hexdigest(),
        }
