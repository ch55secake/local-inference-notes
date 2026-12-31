"""Generate a separate edit command. The measured Focus Edit archive is unchanged."""

import argparse
import hashlib
from pathlib import Path


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError("Expected the matching Focus Edit client")
    return text.replace(before, after)


def prepare(root, *, name_only=False):
    original = root / "ask9.py"
    if not (root / "try_edit.py").is_file() or original.is_symlink():
        raise ValueError("Extract the matching Focus Edit client first")
    expected = "84ccb55e6e476852ad5558d25c9be0cab75aeddbd6fe6019863bf4fd3882e522"
    if hashlib.sha256(original.read_bytes()).hexdigest() != expected:
        raise ValueError("This command needs the recorded Focus Edit client")
    text = original.read_text()
    text = replace(
        text,
        "args = ap.parse_args()",
        """ap.add_argument(
    "--begin-function", action="store_true",
    help="Start the response with the original function name and opening parenthesis.",
)
args = ap.parse_args()
opening = ""
if args.begin_function and (not args.context or not args.edit or args.temperature not in (0, None)):
    ap.error("--begin-function requires --context, --edit and temperature zero.")""",
    )
    text = replace(
        text,
        "    raw = sys.stdin.read()",
        """    raw = sys.stdin.read()
    if args.begin_function:
        import ast
        import re
        code = raw.strip("\\r\\n")
        try:
            nodes = ast.parse(code).body
        except (SyntaxError, ValueError, RecursionError):
            nodes = []
        prefix = re.match(r"(?:async[ \\t]+)?def[ \\t]+[^\\W\\d]\\w*[ \\t]*\\(", code)
        if not prefix or len(nodes) != 1 or not isinstance(nodes[0],(ast.FunctionDef,ast.AsyncFunctionDef)):
            ap.error("Supply a single undecorated Python function with its original name.")
        opening = prefix[0]""",
    )
    text = replace(
        text,
        '    if args.source_drafts:\n        body["vllm_xargs"]',
        """    if opening:
        body["messages"] = turns + [{"role":"assistant","content":opening}]
        body["add_generation_prompt"] = False
        body["continue_final_message"] = True
        body["echo"] = False
    if args.source_drafts:
        body["vllm_xargs"]""",
    )
    text = replace(
        text,
        "        visible = None\n",
        "        visible = None\n        pending = opening\n",
    )
    text = replace(
        text,
        "                    if args.chat or args.bare_function:\n",
        """                    if pending:
                        t = pending + t
                        pending = ""
                    if args.chat or args.bare_function:
""",
    )
    text = replace(
        text,
        "        if args.bare_function:\n            from target import function_only",
        """        if opening:
            print("The client supplied the original function name and opening parenthesis. Counts cover generated tokens only.", file=sys.stderr)
        if args.bare_function:
            from target import function_only""",
    )
    if name_only:
        text = replace(
            text,
            "        opening = prefix[0]",
            "        opening = prefix[0][:-1].rstrip()",
        )
        if text.count("original function name and opening parenthesis") != 2:
            raise ValueError("Unexpected label for the two commands")
        text = text.replace(
            "original function name and opening parenthesis", "original function name"
        )
    code = root / ("ask_name.py" if name_only else "ask_begin.py")
    compile(text, str(code), "exec")
    with code.open("x") as stream:
        stream.write(text)
    return hashlib.sha256(code.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client", type=Path)
    parser.add_argument(
        "--name-only",
        action="store_true",
        help="Stop immediately before the opening parenthesis.",
    )
    options = parser.parse_args()
    print(prepare(options.client, name_only=options.name_only))
