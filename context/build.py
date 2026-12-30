"""Build a separate, private Qwen long-context client beside a prepared installation."""

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rtx3060/qwen35/stride"))
import addon
from stage import replace


def client(root, maximum):
    ask = root / "ask9.py"

    def patch(old, new):
        replace(ask, old, new)

    patch("import ready9", "import ready9\nfrom dialog import Conversation, report")
    patch(
        "args = ap.parse_args()",
        """ap.add_argument(
    "--chat", action="store_true",
    help="Remember turns until this client exits. Type :reset to clear turns."
)
ap.add_argument(
    "--context", type=Path, metavar="FILE",
    help="Put the contents of a local UTF-8 file before the question. Read it once."
)
args = ap.parse_args()
if args.chat and args.interactive:
    ap.error("Use --chat for history or --interactive for independent requests.")
if args.chat:
    args.interactive = True
try:
    session = Conversation(args.context, chat=args.chat)
except (ValueError, OSError) as exc:
    ap.error(str(exc))""",
    )
    patch(
        "Allow up to 3584 output tokens for a short prompt.",
        "Allow up to 8192 output tokens if space permits.",
    )
    patch("args.max_tokens = 3584", "args.max_tokens = 8192")
    patch("args.max_tokens >= 4096", f"args.max_tokens >= {maximum}")
    patch(
        "Use a positive output limit below 4096",
        f"Use a positive output limit below {maximum}",
    )
    patch(
        "if args.drafts and cfg.get",
        f"""if cfg.get("context_window") != {maximum}:
    ap.error("Start the matching long-context server first.")
if args.drafts and cfg.get""",
    )
    patch(
        "    body = {",
        "    turns = session.messages(prompt)\n    text = []\n    body = {",
    )
    patch('"messages": [{"role": "user", "content": prompt}]', '"messages": turns')
    patch("timeout=180", "timeout=900")
    patch(
        '                    print(t, end="", flush=True)',
        '                    if args.chat:\n                        text.append(t)\n                    print(t, end="", flush=True)',
    )
    patch(
        '        n = usage["completion_tokens"]',
        """        if args.chat:
            session.commit(turns, "".join(text))
        n = usage["completion_tokens"]
        if args.gaps:
            print(report(usage, cfg["context_window"]), file=sys.stderr)""",
    )
    patch(
        "        if res.status != 200:",
        """        if res.status == 400 and args.interactive:
            print(f"Request rejected. {res.read(400).decode(errors='replace')}", file=sys.stderr)
            if args.chat:
                print("The turn was skipped. Use :reset if the conversation is full.", file=sys.stderr)
            return
        if res.status != 200:""",
    )
    patch(
        '''                " Use --long for up to 3584 tokens on short prompts."
                if args.max_tokens < 3584
                else " The server context holds 4096 tokens including the prompt."''',
        f'''                " Use --long for up to 8192 output tokens if space permits."
                if args.max_tokens < 8192
                else " Input and output together can use {maximum:,} tokens."''',
    )
    patch(
        '"Ready for prompts. Each nonempty line starts a separate request. Ctrl-D to exit."',
        "session.introduction()",
    )
    patch(
        "            if line.strip():",
        """            if args.chat and line.strip() == ":reset":
                session.reset()
                print("Turn history cleared.", file=sys.stderr, flush=True)
                continue
            if line.strip():""",
    )
    shutil.copyfile(HERE / "dialog.py", root / "dialog.py")
    replace(
        root / "status9.py",
        "Request --quick for relaxed verification.",
        f"Context {maximum:,} tokens including replies. Prefix caching on.",
    )


def profile(root, maximum, fraction, backend, chunk=4096, cache="auto"):
    if backend == "CUSTOM":
        plugin = root / "swift/rake_swift"
        shutil.copyfile(HERE / "mixed.py", plugin / "mixed.py")
        replace(
            plugin / "__init__.py",
            "    window.register()",
            """    window.register()
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
    register_backend(AttentionBackendEnum.CUSTOM, "rake_swift.mixed.MixedBackend")""",
        )
    launch = root / "swift/launch.sh"
    replace(launch, "RAKE_GPU_FRACTION=0.55", f"RAKE_GPU_FRACTION={fraction}")
    replace(
        launch,
        "--max-num-batched-tokens 4096",
        f"--max-num-batched-tokens {chunk} --enable-prefix-caching --enable-prompt-tokens-details --attention-backend {backend}",
    )
    if cache != "auto":
        if cache != "int8_per_token_head" or backend != "TRITON_ATTN":
            raise ValueError("Unexpected KV format")
        replace(
            launch,
            "--attention-backend TRITON_ATTN",
            f"--attention-backend TRITON_ATTN --kv-cache-dtype {cache}",
        )
        replace(
            root / "chat9.sh",
            "high=6G",
            'echo "Experimental 8-bit attention cache. Outputs can change." >&2\nhigh=6G',
        )
    replace(root / "serve.sh", "--max-model-len 4096", f"--max-model-len {maximum}")
    replace(
        root / "serve.sh",
        '        data["draft_lengths"]=[2,4,6,8]',
        f'        data["draft_lengths"]=[2,4,6,8]\n        data["context_window"]={maximum}',
    )
    replace(
        root / "chat9.sh",
        "high=6G",
        f"""echo "Qwen3.5-4B, {maximum:,} tokens for input and output combined. Prefix caching on." >&2
high=6G""",
    )


def enable_three(root):
    """Capture the four-query graph as well (three proposals + one target token)."""
    launch = root / "swift/launch.sh"
    replace(launch, "--max-num-seqs 4", "--max-num-seqs 5")
    replace(launch, "[3,3,4],[4,4,2]", "[3,3,4],[4,4,3],[5,5,2]")
    replace(
        launch,
        '"decode_cudagraph_capture_request_sizes":[1,2,3,4]',
        '"decode_cudagraph_capture_request_sizes":[1,2,3,4,5]',
    )
    hook = root / "swift/rake_swift/window.py"
    replace(hook, "[0, 8, 6, 4, 2]", "[0, 8, 6, 4, 3, 2]")
    replace(hook, "[3, 3, 4], [4, 4, 2]", "[3, 3, 4], [4, 4, 3], [5, 5, 2]")
    replace(hook, "k not in (2, 4, 6, 8)", "k not in (2, 3, 4, 6, 8)")
    replace(
        root / "ask9.py",
        'choices=["2","4","6","8","auto"]',
        'choices=["2","3","4","6","8","auto"]',
    )
    for filename in ("serve.sh", "ask9.py"):
        replace(root / filename, "[2,4,6,8]", "[2,3,4,6,8]")


def checkpoints(root):
    launch = root / "swift/launch.sh"
    replace(
        launch,
        "--enable-prefix-caching",
        "--enable-prefix-caching --prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint",
    )
    plugin = root / "swift/rake_swift"
    shutil.copyfile(HERE / "junction.py", plugin / "junction.py")
    replace(
        root / "ask9.py",
        "    conn = http.client.HTTPConnection(",
        """    if session.prefix and not session.history:
        from dialog import suffix_length
        suffix=suffix_length(cfg,prompt)
        if suffix:
            body.setdefault("vllm_xargs",{})["rake_suffix"]=suffix
    conn = http.client.HTTPConnection(""",
    )
    replace(
        plugin / "__init__.py",
        "    window.register()",
        """    window.register()
    from . import junction
    junction.register()""",
    )


def build(
    out,
    *,
    maximum=131072,
    fraction=0.88,
    backend="CUSTOM",
    chunk=4096,
    three=True,
    fine=True,
    cache="auto",
    early=None,
    tuned=False,
    expand=False,
):
    if out.exists() or out.is_symlink():
        raise FileExistsError("Choose an unused directory")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "long"
        addon.build(root)
        profile(root, maximum, fraction, backend, chunk, cache)
        client(root, maximum)
        if expand:
            if (
                backend != "TRITON_ATTN"
                or cache != "int8_per_token_head"
                or maximum != 262144
            ):
                raise ValueError("Expansion needs the INT8 profile")
            plugin = root / "swift/rake_swift"
            for name in ("int8.py", "unpack.py"):
                shutil.copyfile(HERE / name, plugin / name)
            replace(
                root / "swift/launch.sh",
                "--attention-backend TRITON_ATTN",
                "--attention-backend CUSTOM",
            )
            replace(
                plugin / "__init__.py",
                "    window.register()",
                """    window.register()
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
    register_backend(AttentionBackendEnum.CUSTOM, "rake_swift.int8.ExpandedBackend")""",
            )
        if tuned:
            if backend != "CUSTOM" or cache != "auto":
                raise ValueError("The launch experiment needs the mixed BF16 backend")
            plugin = root / "swift/rake_swift"
            for name in ("tiles.py", "tuned.py"):
                shutil.copyfile(HERE / name, plugin / name)
            replace(
                plugin / "__init__.py",
                "rake_swift.mixed.MixedBackend",
                "rake_swift.tuned.TunedBackend",
            )
        if fine:
            checkpoints(root)
        if early:
            # Retain the two early checkpoint-selection rules for replay.
            if not fine or early not in {"fine", "coarse"}:
                raise ValueError("Unknown boundary rule")
            junction = root / "swift/rake_swift/junction.py"
            replace(
                junction,
                "found < endpoint < limit:",
                "found < endpoint < limit - unit:",
            )
            snippet = junction.read_text()
            snippet = (
                snippet[: snippet.index("        tip = (")]
                + snippet[snippet.index("        pos = choose(") :]
            )
            junction.write_text(snippet)
            if early == "fine":
                replace(junction, "self.block_size,", "self.hash_block_size,")
        if three:
            enable_three(root)
        guide = (HERE / "CHAT.md").read_text()
        guide = guide.replace("131,072", f"{maximum:,}")
        if not three:
            guide = guide.replace("`2`, `3`, `4`", "`2`, `4`")
        if cache != "auto":
            guide = (
                "**Experimental INT8 attention cache. Results can differ from the BF16 profile.**\n\n"
                + guide.replace("~/qwen35/long", "~/qwen35/extended").replace(
                    "over a minute", "several minutes"
                )
            )
        (root / "README.md").write_text(
            guide.replace("../rtx3060/qwen35/warm/SOURCES.md", "SOURCES.md")
        )
        if not (root / "SOURCES.md").exists():
            shutil.copyfile(
                HERE.parent / "rtx3060/qwen35/warm/SOURCES.md", root / "SOURCES.md"
            )
        manifest = root / "SHA256SUMS"
        rows = []
        for f in sorted(root.rglob("*")):
            if f.is_symlink() or f.name.startswith(".") or f.name == "__pycache__":
                raise ValueError(f"Unexpected runtime file {f.name}")
            if f.is_file() and f != manifest:
                f.chmod(0o700 if f.suffix == ".sh" else 0o600)
                rows.append(
                    f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}"
                )
        manifest.write_text("\n".join(rows) + "\n")
        manifest.chmod(0o600)
        root.chmod(0o700)
        shutil.copytree(root, out)


INT8 = {
    "backend": "TRITON_ATTN",
    "maximum": 262144,
    "fraction": 0.89,
    "chunk": 2304,
    "cache": "int8_per_token_head",
}
PROFILES = {
    "aligned": {},
    "tuned": {"tuned": True},
    "control": {"backend": "FLASH_ATTN", "fine": False},
    "mix3": {"fine": False},
    "fa2": {"backend": "FLASH_ATTN", "fraction": 0.91, "three": False, "fine": False},
    "triton": {"backend": "TRITON_ATTN", "three": False, "fine": False},
    "fi": {"backend": "FLASHINFER", "three": False, "fine": False},
    "fine": {"early": "fine"},
    "coarse": {"early": "coarse"},
    "int8a": {**INT8, "three": False, "fine": False},
    "expanded": {**INT8, "expand": True, "fraction": 0.84},
}

PROFILES["extended"] = PROFILES["expanded"]

if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="aligned")
    args = parser.parse_args()
    build(args.destination, **PROFILES[args.profile])
