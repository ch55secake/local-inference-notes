"""Generate an optional Focus client for the exact Qwen3.5 non-thinking template."""

import argparse
import hashlib
from pathlib import Path

EXPECTED = "bee58f4f4bb7c8b29126511eb3a39c03dc38979aacef4fe1e411a90e10ed586c"


def prepare(folder):
    source = folder / "ask9.py"
    if (
        source.is_symlink()
        or hashlib.sha256(source.read_bytes()).hexdigest() != EXPECTED
    ):
        raise ValueError("Extract the recorded Focus client first.")
    text = source.read_text()

    def put(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Unexpected client layout")
        text = text.replace(old, new)

    put(
        "args = ap.parse_args()",
        r"""ap.add_argument(
    "--retain-header", action="store_true",
    help="Keep the original empty Qwen3.5 assistant header when replaying this chat.",
)
args = ap.parse_args()
if args.retain_header and (not args.chat or args.quick or args.edit is not None):
    ap.error("--retain-header requires --chat and normal verification.")""",
    )
    put(
        'if cfg.get("context_window") != 131072:',
        """if args.retain_header:
    if cfg.get("profile") != "sprint4":
        ap.error("Use the Focus Qwen3.5-4B server in sprint4 mode.")
    print("Keeping the fixed empty assistant header. This changes the prompt and may affect answers.", file=sys.stderr)
if cfg.get("context_window") != 131072:""",
    )
    put(
        "def send(prompt):",
        r"""def history(turns):
    # Rebuild only the outbound JSON. Never alter Conversation.history.
    if not args.retain_header:
        return turns
    restored = []
    for turn in turns:
        if turn["role"] != "assistant":
            restored.append(turn)
            continue
        reply = turn["content"]
        if not isinstance(reply, str) or not reply.strip() or any(
            mark in reply for mark in ("<think>", "</think>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>")
        ):
            print("Using plain history for this request because an earlier answer contains markup or is empty.",file=sys.stderr)
            return turns
        restored.append({"role":"assistant","content":"<think>\n\n</think>\n\n" + reply,"reasoning":""})
    return restored


def send(prompt):""",
    )
    put('        "messages": turns,', '        "messages": history(turns),')
    out = folder / "ask_history.py"
    compile(text, str(out), "exec")
    with out.open("x") as stream:
        stream.write(text)
    return hashlib.sha256(out.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(prepare(parser.parse_args().directory))
