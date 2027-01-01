"""Print one UTF-8 attachment. Put files you expect to change last, in a fixed order."""

import argparse
import ast
import io
import sys
import tokenize
from pathlib import Path

MARK = "\n=== "


def name_for(value):
    path = Path(value)
    if (
        path.is_absolute()
        or not path.parts
        or ".." in path.parts
        or any(not c.isprintable() for c in value)
        or " ===" in value
    ):
        raise ValueError(
            f"Expected a relative file name under the current directory: {value!r}"
        )
    return path.as_posix()


def ordered(files, active):
    """Never resort a group when a file's contents or length change."""
    paths = [name_for(p) for p in files]
    end = [name_for(p) for p in active]
    all_paths = set(paths)
    tail = set(end)
    if not paths or len(all_paths) != len(paths) or len(tail) != len(end):
        raise ValueError(
            "Supply a nonempty file list and avoid duplicates in each list"
        )
    if missing := tail - all_paths:
        raise ValueError(
            "Active files missing from the input list: " + ", ".join(sorted(missing))
        )
    return [p for p in paths if p not in tail] + end


def declarations(path, text):
    """Copy every module-level Python signature up to its terminating colon."""
    functions = {
        f.lineno
        for f in ast.parse(text, filename=path).body
        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if not functions:
        return
    lines = text.splitlines(keepends=True)
    start = None
    depth = 0
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        n, c = token.start
        if start is None:
            if n in functions and c == 0 and token.string in ("def", "async"):
                start = n - 1
            continue
        if token.type != tokenize.OP:
            continue
        if token.string in ("(", "[", "{"):
            depth += 1
        elif token.string in (")", "]", "}"):
            depth -= 1
        elif token.string == ":" and not depth:
            yield "".join(lines[start : n - 1]) + lines[n - 1][: c + 1]
            functions.remove(start + 1)
            start = None
    if functions:
        raise ValueError(f"Could not read all declarations in {path}")


def render(
    files,
    active,
    source,
    *,
    header="Source snapshot. Each file begins with its path.\n",
    index="none",
):
    if index not in ("none", "front", "end"):
        raise ValueError("Unexpected index position")
    parts = [header]
    listing = []
    for path in ordered(files, active):
        text = source(path)
        if "\x00" in text:
            raise ValueError(f"Unexpected NUL in text file: {path}")
        parts.append(f"{MARK}{path} ===\n{text}")
        if index != "none" and path.endswith(".py"):
            rows = list(declarations(path, text))
            if rows:
                listing.extend((path, *rows, ""))
    if listing:
        block = "\nPython function index\n\n" + "\n".join(listing) + "\n"
        parts.insert(1 if index == "front" else len(parts), block)
    return "".join(parts)


def read_local(path):
    target = Path(path).resolve(strict=True)
    if not target.is_relative_to(Path.cwd()) or not target.is_file():
        raise ValueError(f"Expected a regular file inside the project: {path}")
    return target.read_bytes().decode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files", nargs="+", help="Explicit paths relative to this directory"
    )
    parser.add_argument(
        "--active",
        action="append",
        default=[],
        metavar="PATH",
        help="Move one listed file to the end. Repeat in a stable order, most frequently edited last.",
    )
    parser.add_argument(
        "--python-index",
        choices=("front", "end"),
        default=None,
        help="Also copy every top-level .py function declaration to one end of the attachment.",
    )
    args = parser.parse_args()
    try:
        result = render(
            args.files, args.active, read_local, index=args.python_index or "none"
        )
    except (ValueError, OSError, RuntimeError, SyntaxError, tokenize.TokenError) as err:
        parser.error(str(err))
    sys.stdout.buffer.write(result.encode("utf-8"))


if __name__ == "__main__":
    main()
