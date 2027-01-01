"""Make a self-contained client beside an existing Qwen3.5 installation."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from client_profiles import CLIENTS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "context"))
import build
from check_client import fixture
from stage import replace

# The older build helpers prepend their own script directories. Keep this
# project first so the fixture loader resolves our edits.py.
sys.path.insert(0, str(HERE))


def checksum(root):
    manifest = root / "SHA256SUMS"
    records = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or path.name.startswith(".") or path.name == "__pycache__":
            raise ValueError(f"Unexpected file {path}")
        if path.is_file() and path != manifest:
            path.chmod(0o700 if path.suffix == ".sh" else 0o600)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            records.append(f"{digest}  {path.relative_to(root).as_posix()}")
    manifest.write_text("\n".join(records) + "\n")


def restore_worker(root, profile):
    """Recreate a recorded private package inside the fresh temporary build."""
    snapshots = HERE / "snapshots"
    hashes = json.loads((snapshots / "manifests.json").read_text())
    if profile not in hashes or profile not in PROFILES:
        raise ValueError(f"No recorded worker for {profile}")
    plugin = root / "swift/rake_swift"
    for file in (snapshots / profile).glob("*.py.txt"):
        if file.stem not in ("midpoint.py", "refresh.py", "draft.py"):
            raise ValueError(file)
        shutil.copyfile(file, plugin / file.stem)
    if profile in ("draft", "tail", "wide"):
        (plugin / "pages.py").unlink()
    if profile == "draft":
        (plugin / "tail.py").unlink()
    checksum(root)
    observed = hashlib.sha256((root / "SHA256SUMS").read_bytes()).hexdigest()
    if observed != hashes[profile]:
        raise ValueError(f"Recorded files for {profile} differ from reconstruction")


def enable_seven(root):
    """Fit seven draft positions and one target query in one 32-row tile."""
    launch = root / "swift/launch.sh"
    replace(launch, "--max-num-seqs 5", "--max-num-seqs 6")
    replace(
        launch,
        "[2,2,6],[3,3,4],[4,4,3],[5,5,2]",
        "[2,2,7],[3,3,6],[4,4,4],[5,5,3],[6,6,2]",
    )
    replace(
        launch,
        '"decode_cudagraph_capture_request_sizes":[1,2,3,4,5]',
        '"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6]',
    )
    hook = root / "swift/rake_swift/window.py"
    replace(hook, "[0, 8, 6, 4, 3, 2]", "[0, 8, 7, 6, 4, 3, 2]")
    replace(
        hook,
        "[2, 2, 6], [3, 3, 4], [4, 4, 3], [5, 5, 2]",
        "[2, 2, 7], [3, 3, 6], [4, 4, 4], [5, 5, 3], [6, 6, 2]",
    )
    original = hook.read_text()
    key = "k not in (2, 3, 4, 6, 8)"
    if original.count(key) != 2:
        raise ValueError("Unexpected proposal schedule")
    hook.write_text(original.replace(key, "k not in (2, 3, 4, 6, 7, 8)"))
    replace(
        root / "ask9.py",
        'choices=["2","3","4","6","8","auto"]',
        'choices=["2","3","4","6","7","8","auto"]',
    )
    for filename in ("serve.sh", "ask9.py"):
        replace(root / filename, "[2,3,4,6,8]", "[2,3,4,6,7,8]")


def focus_client(root, int8=False):
    import json

    shutil.copyfile(HERE / "try_file.py", root / "try_file.py")
    shutil.copyfile(HERE / "temperatures.py", root / "temperatures.py")
    (root / "samples").mkdir()
    for size in (32768, 49152, 65536):
        before, _, *keys = fixture(size)
        (root / "samples" / f"{size}.json").write_text(json.dumps([before, *keys]))
    shutil.copyfile(HERE / "reload_file.py", root / "reload_file.py")
    ask = root / "ask9.py"
    replace(
        ask,
        "from dialog import Conversation, report",
        "from dialog import report\nfrom reload_file import FileSession as Conversation",
    )
    replace(
        ask, "Read it once.", "Type :reload in an interactive session to read it again."
    )
    replace(
        ask,
        '            if args.chat and line.strip() == ":reset":',
        """            if args.context is not None and line.strip() == ":reload":
                print(session.reload_file(), file=sys.stderr, flush=True)
                continue
            if args.chat and line.strip() == ":reset":""",
    )
    shutil.copyfile(HERE / "target.py", root / "target.py")
    replace(
        ask,
        "args = ap.parse_args()",
        """ap.add_argument(
    "--bare-function", action="store_true",
    help="With --edit, wait for one complete same-name Python function and remove an outer code fence. No execution or semantic checks.",
)
args = ap.parse_args()
if args.bare_function and args.edit is None:
    ap.error("--bare-function needs --edit.")""",
    )
    replace(
        ask,
        "    turns = session.messages(prompt)",
        """    if args.edit and session.prefix:
        from target import arrange
        turns, prompt = arrange(session.prefix, prompt, "separate")
    else:
        turns = session.messages(prompt)""",
    )
    replace(
        ask,
        """                    if args.chat:
                        text.append(t)
                    print(t, end="", flush=True)""",
        """                    if args.chat or args.bare_function:
                        text.append(t)
                    if not args.bare_function:
                        print(t, end="", flush=True)""",
    )
    replace(
        ask,
        """        print(flush=True)
        if not finished or not usage or not chunks or visible is None:
            sys.exit("Incomplete stream")""",
        """        if not args.bare_function:
            print(flush=True)
        if not finished or not usage or not chunks or visible is None:
            sys.exit("Incomplete stream")
        if args.bare_function:
            from target import function_only
            try:
                result = function_only(raw, "".join(text), reason)
            except ValueError as exc:
                sys.exit(f"{exc} No function emitted. Rerun without --bare-function to inspect the reply.")
            print(result, flush=True)
            print(
                f"Function emitted in {time.perf_counter() - entered:.3f} s. "
                f"Model stream began after {visible * 1000:.0f} ms, {usage['completion_tokens']} generated tokens. "
                "Review the change before using it.",
                file=sys.stderr,
            )
            if args.gaps:
                print(report(usage, cfg["context_window"]), file=sys.stderr)
            return""",
    )
    # Keep first reported token, first visible text and completion on one
    # clock, including endpoint checks and the suffix-count request.
    replace(
        ask,
        "        start = time.perf_counter()",
        "        setup = time.perf_counter() - entered",
    )
    for name in ("dt", "elapsed"):
        replace(
            ask,
            f"{name} = time.perf_counter() - start",
            f"{name} = time.perf_counter() - entered",
        )
    replace(
        ask,
        """        waiting = start - entered
        if waiting >= 0.025:
            print(
                f"Before request {waiting:.3f} s. Including this wait, {1000 * (waiting + visible):.0f} ms to first text, {elapsed + waiting:.3f} s to finish ({n / (elapsed + waiting):.1f} tokens/s).",
                file=sys.stderr,
            )""",
        """        if args.gaps or setup >= 0.025:
            print(
                f"Client setup took {setup * 1000:.0f} ms, included in the times below.",
                file=sys.stderr,
            )""",
    )
    guide = (HERE / "CHAT.md").read_text()
    if int8:
        guide = guide.replace("~/qwen35/focus", "~/qwen35/focus8")
        guide = guide.replace(
            "The attention cache is BF16.",
            "The attention cache is INT8 with a scale per token and head.",
        )
        guide = guide.replace(
            "# Using Qwen with a changing file",
            "# Using Qwen with a changing file and an 8-bit cache\n\n"
            "This optional variant stores the attention cache in INT8. "
            "The extra capacity can help when switching between files. "
            "Quantization can change the answers. Use `focus` for BF16.",
        )
    (root / "README.md").write_text(
        guide.replace("../rtx3060/qwen35/warm/SOURCES.md", "SOURCES.md")
    )


def shared_supervisor(root):
    guard = root / "temperatures.py"
    replace(guard, "CPU_LIMIT = 90", "CPU_LIMIT = 84")
    replace(guard, '("GPU", self.gpu, 82)', '("GPU", self.gpu, 80)')
    replace(guard, "GPU 82°C, CPU 90°C", "GPU 80°C, CPU 84°C")
    replace(
        guard,
        "        raise RuntimeError(reason)",
        """        raise RuntimeError(reason)
    if os.environ.get("RAKE_YIELD_TO_BUILD") == "1":
        from quiet import building

        if building():
            raise RuntimeError("A build worker is active. Stopping this server.")""",
    )


def edit_client(root):
    """Bundle the opt-in proposal method and its repeatable terminal exercise."""
    import edit_cases
    import source_trials

    ask = root / "ask9.py"
    replace(
        ask,
        "args = ap.parse_args()",
        """ap.add_argument(
    "--source-drafts", action="store_true",
    help="With --context and --edit at temperature zero, propose text from the prompt for normal verification. Defaults to seven proposals with a neural fallback.",
)
ap.add_argument("--cache-group", help="Optional prefix-cache namespace for a comparison or project.")
args = ap.parse_args()
if args.cache_group is not None and not (1 <= len(args.cache_group) <= 96 and args.cache_group.isascii() and args.cache_group.replace("-","").replace("_","").isalnum()):
    ap.error("--cache-group needs 1 to 96 alphanumeric characters, hyphens or underscores.")
if args.source_drafts:
    if args.edit is None or args.context is None or args.temperature not in (0, None):
        ap.error("--source-drafts needs --context, --edit and temperature zero.")
    if args.drafts not in (None,"6","7"):
        ap.error("--source-drafts supports six or seven proposals.")
    args.drafts = args.drafts or "7"
""",
    )
    replace(
        root / "serve.sh",
        '        data["context_window"]=131072',
        '        data["context_window"]=131072\n        data["source_drafts"]=True',
    )
    replace(
        ask,
        'if cfg.get("context_window") != 131072:',
        """if args.source_drafts and cfg.get("source_drafts") is not True:
    ap.error("Start the matching Focus Edit server first.")
if cfg.get("context_window") != 131072:""",
    )
    replace(
        ask,
        "    if session.prefix and not args.no_text_cache:",
        """    if args.source_drafts:
        body["vllm_xargs"]["rake_proposal"]="source"
    if args.cache_group:
        body["cache_salt"]=args.cache_group
    if session.prefix and not args.no_text_cache:""",
    )
    shared_supervisor(root)
    for name in ("quiet.py", "try_edit.py"):
        shutil.copyfile(HERE / name, root / name)
    (root / "samples/changes.json").write_text(
        json.dumps(list(edit_cases.cases()), indent=2) + "\n"
    )
    code = source_trials.collect()
    for n in source_trials.SIZES:
        (root / "samples" / f"project-{n}.txt").write_text(
            source_trials.archive(n, code)
        )
    file = root / "README.md"
    s = file.read_text().replace("~/qwen35/focus", "~/qwen35/focus-edit")
    s = s.replace("82°C", "80°C").replace("90°C", "84°C")
    s = s.replace(
        "python3 -SB temperatures.py --serve demo",
        "RAKE_YIELD_TO_BUILD=1 python3 -SB temperatures.py --serve demo",
    )
    head, body = s.split("\n", 1)
    file.write_text(
        head + "\n\n" + (HERE / "SOURCE-EDITS.md").read_text().strip() + "\n" + body
    )


def protect_command(root):
    """Opt in to a single recency update on the original file checkpoint."""
    ask = root / "ask9.py"
    replace(
        ask,
        "args = ap.parse_args()",
        """ap.add_argument("--keep-file", action="store_true",
    help="Give the existing shared file checkpoint priority when editing.")
args = ap.parse_args()
if args.keep_file and not args.source_drafts:
    ap.error("--keep-file requires --source-drafts.")""",
    )
    replace(
        ask,
        '        body["vllm_xargs"]["rake_proposal"]="source"',
        """        body["vllm_xargs"]["rake_proposal"]="source"
        body["vllm_xargs"]["rake_keep_file"]=int(args.keep_file)""",
    )
    replace(
        root / "serve.sh",
        'data["source_drafts"]=True',
        'data["source_drafts"]=True\n        data["protect_file"]=True',
    )
    replace(
        ask,
        'if args.source_drafts and cfg.get("source_drafts") is not True:',
        """if args.keep_file and cfg.get("protect_file") is not True:
    ap.error("Start the matching file priority server first.")
if args.source_drafts and cfg.get("source_drafts") is not True:""",
    )


def pair_client(root):
    """Expose the two-file policy on the private BF16 file client."""
    ask = root / "ask9.py"
    replace(
        ask,
        "Give the existing shared file checkpoint priority when editing.",
        "Prefer up to two attached files when reusing existing checkpoints.",
    )
    replace(
        ask,
        'if args.keep_file and not args.source_drafts:\n    ap.error("--keep-file requires --source-drafts.")',
        'if args.keep_file and (args.context is None or args.quick):\n    ap.error("--keep-file needs --context and normal verification.")',
    )
    replace(
        ask,
        '        body["vllm_xargs"]["rake_keep_file"]=int(args.keep_file)',
        '    if session.prefix:\n        body.setdefault("vllm_xargs", {})["rake_keep_file"]=int(args.keep_file)',
    )
    replace(
        root / "serve.sh",
        'data["protect_file"]=True',
        'data["protect_file"]=True\n        data["active_files"]=True',
    )
    replace(
        ask,
        'if args.keep_file and cfg.get("protect_file") is not True:',
        'if args.keep_file and cfg.get("active_files") is not True:',
    )
    (root / "README.md").rename(root / "SOURCE-EDITS.md")
    sub = root / "SOURCE-EDITS.md"
    sub.write_text(
        sub.read_text()
        .replace("focus-edit", "focus-pair")
        .replace("Focus Edit", "Focus Pair")
    )
    shutil.copyfile(HERE / "TWO-CHATS.md", root / "README.md")


def project_client(root):
    """Package the isolated four-draft worker for one private reader."""
    ask = root / "ask9.py"
    for script in ("try_projects.py", "quiet.py"):
        shutil.copyfile(HERE / script, root / script)
    replace(ask, 'choices=["2","3","4","6","7","8","auto"]', 'choices=["2","3","4"]')
    replace(
        ask,
        "Single-stream draft length. Default 4. Auto uses recent acceptance. Incompatible with --quick.",
        "Single-stream draft length. Default 4.",
    )
    replace(ask, "Defaults to six drafts", "Defaults to four drafts")
    replace(
        ask, '    args.drafts = args.drafts or "6"', 'args.drafts = args.drafts or "4"'
    )
    replace(
        ask,
        "args = ap.parse_args()",
        """ap.add_argument(
    "--checkpoints", choices=["tail","spread","ends"],
    help="For attached files, refresh earlier states near the end (default), across the file, or keep the two endpoints only."
)
args = ap.parse_args()
if args.checkpoints and args.context is None:
    ap.error("--checkpoints needs --context.")
if args.quick or args.raw:
    ap.error("Projects supports normal verification only.")""",
    )
    for desc in (
        "Use relaxed verification for creative text on swift, swift4 or sprint4. Accuracy may fall.",
        "With --quick, reuse the previous unrestricted sampler. Expect loops and errors.",
    ):
        replace(ask, f'help="{desc}"', "help=argparse.SUPPRESS")
    for path in (ask, root / "serve.sh"):
        replace(path, "[2,3,4,6,7,8]", "[2,3,4]")
    replace(
        ask,
        "    if session.prefix and not args.no_text_cache:",
        """    if session.prefix and args.checkpoints != "ends":
        body["vllm_xargs"]["rake_anchors"] = args.checkpoints or "tail"
    if session.prefix and not args.no_text_cache:""",
    )
    shared_supervisor(root)
    (root / "README.md").write_text(
        (HERE / "PROJECTS.md")
        .read_text()
        .replace("../rtx3060/qwen35/warm/SOURCES.md", "SOURCES.md")
    )


def during_client(root):
    """Expose the experimental rule without changing the recorded client."""
    ask = root / "ask9.py"
    replace(
        ask,
        'choices=["tail","spread","ends"]',
        'choices=["tail","spread","ends","during"]',
    )
    replace(
        ask,
        "For attached files, refresh earlier states near the end (default), across the file, or keep the two endpoints only.",
        "For attached files, tail (default) favours late edits. Spread saves states throughout the file. During also protects states as the file loads. Ends keeps only the two endpoints.",
    )
    replace(
        root / "try_projects.py",
        'choices=["tail", "spread", "ends"]',
        'choices=["tail", "spread", "ends", "during"]',
    )
    guide = root / "README.md"
    text = (
        guide.read_text()
        .replace("projects.zip", "projects-during.zip")
        .replace("~/qwen35/projects", "~/qwen35/projects-during")
    )
    start, body = text.split("\n", 1)
    guide.write_text(
        start + "\n\n" + (HERE / "DURING.md").read_text().strip() + "\n" + body
    )


def int8_backend(root):
    """Keep vLLM's native per-token INT8 writer and scale layout."""
    plugin = root / "swift/rake_swift"
    shutil.copyfile(HERE / "byte_attention.py", plugin / "mixed.py")
    shutil.copyfile(HERE / "followup.py", plugin / "followup.py")
    for name in ("tiles.py", "unpack.py"):
        shutil.copyfile(HERE.parent / "context" / name, plugin / name)
    replace(plugin / "unpack.py", "LIMIT = 262144", "LIMIT = 131072")
    replace(plugin / "refresh.py", "block_size == 576", "block_size == 1152")
    replace(plugin / "recent.py", "PAGE = 576", "PAGE = 1152")
    replace(
        plugin / "recent.py", "BF16 Qwen3.5-4B with 576", "INT8 Qwen3.5-4B with 1152"
    )
    replace(plugin / "pages.py", "page != 576", "page != 1152")
    replace(
        root / "swift/launch.sh",
        "--attention-backend CUSTOM",
        "--attention-backend CUSTOM --kv-cache-dtype int8_per_token_head",
    )
    replace(
        root / "chat9.sh",
        "high=6G",
        'echo "Experimental 8-bit attention cache. Outputs can change." >&2\nhigh=6G',
    )


def assemble(
    destination,
    *,
    recorded=None,
    retain=True,
    chunk=4096,
    maximum=131072,
    window=None,
    tail=False,
    wide=False,
    pages=0,
    midpoint=False,
    seven=False,
    client=False,
    refresh=False,
    admission=False,
    recent=False,
    staged=False,
    memo=False,
    followup=False,
    int8=False,
    file_end=False,
    coalesce=False,
    crossover=False,
    source_proposals=False,
    backoff=False,
    longer=False,
    use_hint=False,
    fast_edit=False,
    preload=False,
    larger_pool=False,
    group_heads=0,
    extra_pool=False,
    final_refresh=False,
    extended_chat=False,
    latest_turn=False,
    skip_marker=False,
    cache_lookahead=False,
    write_turn=False,
    replay_tail=False,
    output_rows=False,
    last_rows=False,
    revisits=False,
    resident=False,
    trio=False,
    anchors=False,
    spread=False,
    isolated=False,
    during=False,
    replay_ssm=False,
    fine_match=False,
    protect_file=False,
    active_files=False,
    expose_pair=False,
    name_cache=False,
):
    if preload and not (fast_edit and client):
        raise ValueError("File preload needs the combined edit client")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "client"
        if resident and (int8 or staged or not revisits):
            raise ValueError("Full-path comparison uses BF16 without staging")
        if during and not isolated:
            raise ValueError(
                "Active checkpoint experiment requires namespace isolation"
            )
        if isolated and not spread:
            raise ValueError("Namespace controls require the spacing profile")
        if spread and not anchors:
            raise ValueError("Spacing needs earlier checkpoints")
        if anchors and not trio:
            raise ValueError("Interior checkpoints need the four-draft BF16 profile")
        if trio and (not resident or not seven):
            raise ValueError("The four-draft test needs the BF16 two-file policy")
        fraction = 0.91 if resident else 0.85 if int8 else 0.88
        if trio:
            fraction = 0.93
        build.build(root, chunk=chunk, maximum=maximum, fraction=fraction)
        if seven:
            enable_seven(root)
        if retain:
            replace(
                root / "swift/launch.sh",
                "--enable-prefix-caching",
                "--enable-prefix-caching --prefix-cache-retention-interval None",
            )
        if midpoint:
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "midpoint.py", plugin / "midpoint.py")
            if midpoint == "early":
                replace(
                    plugin / "midpoint.py",
                    "CONSERVATIVE = False",
                    "CONSERVATIVE = True",
                )
            replace(
                plugin / "__init__.py",
                "    junction.register()",
                "    junction.register()\n    from . import midpoint\n    midpoint.register()",
            )
        if window is not None:
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "draft.py", plugin / "draft.py")
            shutil.copyfile(HERE / "tail.py", plugin / "tail.py")
            shutil.copyfile(HERE / "pages.py", plugin / "pages.py")
            if pages:
                if window != 0:
                    raise ValueError("Choose just one proposal context setting")
                replace(
                    plugin / "draft.py", "RECENT_PAGES = 0", f"RECENT_PAGES = {pages}"
                )
            if tail:
                replace(
                    plugin / "draft.py", "PREFILL_TAIL = False", "PREFILL_TAIL = True"
                )
                replace(
                    plugin / "__init__.py",
                    "        draft = original(target_model, vllm_config)",
                    """        draft = original(target_model, vllm_config)
        from .mixed import MixedBackend
        if (
            MixedBackend.forward_includes_kv_cache_update
            or draft.model.num_mtp_layers != 1
            or len(draft.model.layers) != 1
            or vllm_config.speculative_config.num_speculative_tokens > 8
        ):
            raise ValueError("Need one MTP layer, external KV writes and at most eight drafts")""",
                )
            if window != 4096:
                replace(plugin / "draft.py", "WINDOW = 4096", f"WINDOW = {window}")
            replace(
                plugin / "__init__.py",
                "rake_swift.mixed.MixedBackend",
                "rake_swift.draft.DraftBackend",
            )
            if wide:
                shutil.copyfile(HERE / "wide.py", plugin / "wide.py")
                shutil.copyfile(HERE.parent / "context/tiles.py", plugin / "tiles.py")
                replace(
                    plugin / "__init__.py",
                    "rake_swift.draft.DraftBackend",
                    "rake_swift.wide.WideBackend",
                )
        if refresh:
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "refresh.py", plugin / "refresh.py")
            if refresh == "all":
                replace(
                    plugin / "refresh.py", "ALIGNED_ONLY = True", "ALIGNED_ONLY = False"
                )
            replace(
                plugin / "__init__.py",
                "    midpoint.register()",
                "    midpoint.register()\n    from . import refresh\n    refresh.register()",
            )
        if admission:
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "admission.py", plugin / "admission.py")
            replace(
                plugin / "__init__.py",
                "    refresh.register()",
                "    refresh.register()\n    from . import admission\n    admission.register()",
            )
        if recent:
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "recent.py", plugin / "recent.py")
            replace(
                plugin / "__init__.py",
                "    refresh.register()",
                "    refresh.register()\n    from . import recent\n    recent.register()",
            )
        if staged:
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "staged.py", plugin / "staged.py")
            replace(
                plugin / "mixed.py",
                "        n = m.num_actual_tokens",
                """        from .staged import eligible, prefill
        if eligible(m, query, kv_cache):
            if not getattr(self, "_rake_staged", False):
                self._rake_staged = True
                print("Contiguous prefill workspace", layer.layer_name, flush=True)
            return prefill(query, kv_cache, m, output, self.scale)
        n = m.num_actual_tokens""",
            )
        if followup:
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "followup.py", plugin / "followup.py")
            replace(
                plugin / "mixed.py",
                "        n = m.num_actual_tokens",
                """        from .followup import attend, eligible as split
        if split(m, query, kv_cache):
            if not getattr(self, "_rake_followup", False):
                self._rake_followup = True
                print("Split follow-up attention", layer.layer_name, m.max_query_len, m.max_seq_len, flush=True)
            return attend(query, kv_cache, m, output, self.scale)
        n = m.num_actual_tokens""",
            )
        if memo:
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "text_blocks.py", plugin / "text_blocks.py")
            replace(
                plugin / "__init__.py",
                "    recent.register()",
                "    recent.register()\n    from . import text_blocks\n    text_blocks.register()",
            )
        if int8:
            if (
                wide
                or staged
                or followup
                or not recent
                or not refresh
                or maximum != 131072
            ):
                raise ValueError("INT8 uses a dedicated attention backend")
            int8_backend(root)
        if file_end:
            if not recent:
                raise ValueError("File boundaries need the Recent policy")
            plugin = root / "swift/rake_swift"
            code = (HERE / "file_end.py").read_text()
            if int8:
                # All four groups use twice as many positions per physical
                # page. Keep the 64-token prefix hash unit unchanged.
                if code.count("576") != 6:
                    raise ValueError("Unexpected file boundary geometry")
                code = code.replace("576", "1152")
            (plugin / "file_end.py").write_text(code)
            replace(
                plugin / "junction.py",
                "from functools import wraps",
                "from functools import wraps\nfrom .file_end import unit",
            )
            replace(
                plugin / "junction.py", "self.block_size,", "unit(self, request, args),"
            )
            replace(
                plugin / "__init__.py",
                "    recent.register()",
                "    recent.register()\n    from . import file_end\n    file_end.register()",
            )
        if name_cache:
            if not client or not backoff or not memo or int8 or protect_file:
                raise ValueError("The name experiment needs the BF16 edit client")
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "name_prefill.py", plugin / "name_prefill.py")
            replace(
                plugin / "__init__.py",
                "    text_blocks.register()",
                "    text_blocks.register()\n    from . import name_prefill\n    name_prefill.register()",
            )
        if protect_file:
            if not file_end or int8 or fine_match or not recent:
                raise ValueError(
                    "File checkpoint experiment requires the standard indexed BF16 profile"
                )
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "protect_file.py", plugin / "protect_file.py")
            replace(
                plugin / "__init__.py",
                "    file_end.register()",
                "    file_end.register()\n    from . import protect_file\n    protect_file.register()",
            )
        if active_files:
            if not protect_file:
                raise ValueError(
                    "The active file test requires file checkpoint auditing"
                )
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "active_files.py", plugin / "active_files.py")
            replace(
                plugin / "__init__.py",
                "    protect_file.register()",
                "    protect_file.register()\n    from . import active_files\n    active_files.register()",
            )
        if coalesce:
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "page_copy.py", plugin / "page_copy.py")
            replace(
                plugin / "__init__.py",
                "    window.register()",
                "    window.register()\n    from . import page_copy\n    page_copy.register()",
            )
        if fine_match:
            if int8 or replay_ssm or not file_end:
                raise ValueError("The finer grid needs the indexed BF16 service")
            import re

            if fine_match is not True and fine_match != 16:
                raise ValueError("Choose 32 or 16 tokens for fine matching")
            size = "32" if fine_match is True else "16"
            replace(
                root / "swift/launch.sh",
                "--prefix-match-unit 64",
                "--prefix-match-unit " + size,
            )
            plugin = root / "swift/rake_swift"
            for name, matches in (("recent", 2), ("refresh", 1), ("file_end", 11)):
                code = plugin / (name + ".py")
                finer, n = re.subn(r"\b64\b", size, code.read_text())
                if n != matches:
                    raise ValueError(f"Unexpected match unit in {name}")
                code.write_text(finer)
        if replay_ssm:
            if int8 or not file_end or pages != 5:
                raise ValueError("ReplaySSM experiment needs five recent BF16 pages")
            # Both shapes round to 768 tokens. Only the smaller reservation
            # is accepted by the GDN verification kernel.
            plugin = root / "swift/rake_swift"
            for name, matches in (
                ("pages", 1),
                ("staged", 1),
                ("followup", 2),
                ("recent", 2),
                ("refresh", 1),
                ("file_end", 6),
            ):
                module = plugin / (name + ".py")
                source = module.read_text()
                if source.count("576") != matches:
                    raise ValueError(f"Unexpected geometry in {name}")
                module.write_text(source.replace("576", "768"))
            replace(
                root / "swift/launch.sh",
                "--enable-prefix-caching",
                "--enable-prefix-caching --use-replayssm --replayssm-buffer-len 16"
                if replay_ssm == "eight"
                else "--enable-prefix-caching --mamba-backend triton --use-replayssm --replayssm-buffer-len 32",
            )
        if revisits:
            if int8 or not file_end:
                raise ValueError("The switch test uses the indexed BF16 service")
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "revisits.py", plugin / "revisits.py")
            code = plugin / "recent.py"
            replace(
                code,
                "from functools import wraps",
                "from functools import wraps\nfrom .revisits import save, promote_return",
            )
            line = "pool._rake_previous = remember(pool, request, attention, recurrent)"
            replace(
                code,
                line,
                line
                + "\n            save(pool, request, pool._rake_previous, PAGE, STRIDE)",
            )
            replace(
                code,
                "count = promote(pool, path[1])",
                "count = promote_return(pool, request, path[1], STRIDE, promote)",
            )
        if resident:
            shutil.copyfile(HERE / "resident.py", plugin / "resident.py")
            replace(
                code,
                "from .revisits import save, promote_return",
                "from .revisits import save\nfrom .resident import promote_two as promote_return",
            )
        if trio or replay_ssm is True:
            # Reserve only the four positions used by this single-stream test.
            launch = root / "swift/launch.sh"
            replace(launch, "--max-num-seqs 6", "--max-num-seqs 4")
            replace(launch, '"num_speculative_tokens":8', '"num_speculative_tokens":4')
            replace(
                launch,
                "[[1,1,8],[2,2,7],[3,3,6],[4,4,4],[5,5,3],[6,6,2]]",
                "[[1,1,4],[2,2,3],[3,4,2]]",
            )
            replace(
                launch,
                '"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6]',
                '"decode_cudagraph_capture_request_sizes":[1,2,3,4]',
            )
        if trio:
            replace(code, "if len(boundaries) == 2:", "if len(boundaries) == 1:")
            replace(code, "up to two existing", "one existing")
            replace(
                code,
                "count = promote_return(pool, request, path[1], STRIDE, promote)",
                """if self.num_speculative_blocks != 4 or self.block_size != PAGE:
                raise RuntimeError("Unexpected recurrent reservation")
            count = promote_return(pool, request, path[1], STRIDE, promote)""",
            )
            policy = plugin / "resident.py"
            replace(
                policy,
                "three groups of three recurrent pages",
                "three groups of six recurrent pages",
            )
            replace(policy, "transient = 1 + 3 * 3 + 1", "transient = 1 + 3 * 6 + 1")
            replace(
                policy,
                "    key = identify(request, stride)",
                """    key = identify(request, stride)
    if TRACE:
        print("Prior paths busy", pool.num_gpu_blocks - pool.get_num_free_blocks(), pool.num_gpu_blocks, int(flags.get("rake_keep_two", True) is True), flush=True)""",
            )
        if anchors:
            shutil.copyfile(HERE / "anchors.py", plugin / "anchors.py")
            replace(
                policy,
                "            moved = promote(pool, older[1].full)",
                """            if flags.get("rake_anchors") == "tail":
                from .anchors import refresh
                refresh(pool, older, needed, promote, TRACE)
            moved = promote(pool, older[1].full)""",
            )
        if spread:
            shutil.copyfile(HERE / "placement.py", plugin / "placement.py")
            replace(
                policy,
                '            if flags.get("rake_anchors") == "tail":',
                """            if flags.get("rake_anchors") == "spread":
                from .placement import refresh
                refresh(pool, older, needed, promote, TRACE)
            elif flags.get("rake_anchors") == "tail":""",
            )
        if isolated:
            shutil.copyfile(HERE / "scope.py", plugin / "scope.py")
            replace(
                code,
                "from .revisits import save",
                "from .revisits import save\nfrom .scope import enter",
            )
            replace(
                code,
                "        pool._rake_previous = None",
                "        enter(pool, request)\n        pool._rake_previous = None",
            )
            line = '        path = getattr(pool, "_rake_previous", None)'
            replace(code, line, "        enter(pool, request)\n" + line)
        if during:
            shutil.copyfile(HERE / "active_states.py", plugin / "active_states.py")
            replace(
                policy,
                'if flags.get("rake_anchors") == "spread":',
                'if flags.get("rake_anchors") in ("spread","during"):',
            )
            call = "            count = promote_return(pool, request, path[1], STRIDE, promote)"
            replace(
                code,
                call,
                "            from .active_states import prefill\n"
                "            prefill(pool, request, path[1], STRIDE, total_computed_tokens, promote)\n"
                + call,
            )
        if source_proposals:
            if not coalesce or not seven:
                raise ValueError(
                    "Source proposals require the wide single-stream profile"
                )
            plugin = root / "swift/rake_swift"
            shutil.copyfile(
                HERE / "source_proposals.py", plugin / "source_proposals.py"
            )
            shutil.copyfile(
                HERE.parent / "rtx3060/rake_align.py", plugin / "rake_align.py"
            )
            replace(
                plugin / "__init__.py",
                "    page_copy.register()",
                "    page_copy.register()\n    from . import source_proposals\n    source_proposals.register()",
            )
        if backoff:
            if not source_proposals:
                raise ValueError("The fallback requires verified source proposals")
            shutil.copyfile(HERE / "backoff.py", plugin / "backoff.py")
            replace(
                plugin / "window.py",
                "    if k in LOOKUP[owner.num_spec_tokens]:",
                """    from .backoff import choose
    k = choose(req, k)
    if k in LOOKUP[owner.num_spec_tokens]:""",
            )
            router = plugin / "source_proposals.py"
            replace(
                router, "    calls: int = 0", "    calls: int = 0\n    neural: int = 0"
            )
            replace(
                router,
                "        if item is None:\n            return propose(",
                """        if item is None:
            if kw.get("num_speculative_tokens") == 6:
                active = route_for(getattr(self, "_rake_routes", None), input_batch,
                                   {**kw, "num_speculative_tokens": 7})
                if active:
                    active.neural += 1
            return propose(""",
            )
            replace(
                router,
                '                        print("Source proposals", item.width, item.calls, flush=True)',
                """                        print("Source proposals", item.width, item.calls, flush=True)
                        print("Fallback counts", item.calls, item.neural, flush=True)""",
            )
        if fast_edit and not (
            client and longer and use_hint and expose_pair and not int8
        ):
            raise ValueError(
                "The combined edit client needs the two-path BF16 worker and both proposal rules"
            )
        if longer:
            if not backoff or (client and not fast_edit):
                raise ValueError("Longer groups need a research worker with fallback")
            import longer as extra

            extra.configure(root, int8=int8)
        if last_rows:
            if int8 or client or not file_end or longer:
                raise ValueError(
                    "MTP row experiment requires a private BF16 Edge worker"
                )
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "last_rows.py", plugin / "last_rows.py")
            replace(
                plugin / "draft.py",
                "            return attend_tail(",
                "            from . import last_rows\n"
                "            last_rows.begin(query.shape[0])\n"
                "            return attend_tail(",
            )
            replace(
                plugin / "__init__.py",
                "        fc = draft.model.fc",
                "        from . import last_rows\n"
                "        last_rows.install(draft)\n"
                "        fc = draft.model.fc",
            )
        if output_rows:
            if not int8 or not memo:
                raise ValueError("Output comparison requires the indexed INT8 worker")
            import output_rows as output_setup

            output_setup.configure(root)
        if use_hint:
            if not backoff or (client and not fast_edit) or int8:
                raise ValueError(
                    "The MTP hint requires an isolated BF16 backoff worker"
                )
            import weak_match

            weak_match.configure(root)
        if crossover:
            if not coalesce or client:
                raise ValueError("The copy experiment needs an isolated server")
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "copy_toggle.py", plugin / "copy_toggle.py")
            replace(
                plugin / "__init__.py",
                "    page_copy.register()",
                "    page_copy.register()\n    from . import copy_toggle\n    copy_toggle.register()",
            )
        if client:
            focus_client(root, int8=int8)
            if memo:
                ask = root / "ask9.py"
                replace(
                    ask,
                    "args = ap.parse_args()",
                    'ap.add_argument("--no-text-cache", action="store_true", help="Skip the local file token cache for this request.")\nargs = ap.parse_args()',
                )
                replace(
                    ask,
                    "    if session.prefix and not session.history:",
                    """    if session.prefix and not args.no_text_cache:
        body["chat_template_kwargs"]["rake_cache_text"] = True
    if session.prefix and not session.history:""",
                )
            if backoff:
                edit_client(root)
            if name_cache:
                import begin_client

                begin_client.prepare(root, name_only=True)
                (root / "README.md").rename(root / "SOURCE-EDITS.md")
                path = root / "SOURCE-EDITS.md"
                path.write_text(
                    path.read_text()
                    .replace("focus-edit", "focus-name")
                    .replace("Focus Edit", "Focus Name")
                )
                shutil.copyfile(HERE / "START-NAME.md", root / "README.md")
            if protect_file:
                protect_command(root)
            if expose_pair:
                if not active_files:
                    raise ValueError("Pair chat requires active files")
                pair_client(root)
            if fast_edit:
                import fast_client

                fast_client.prepare(root)
                if preload:
                    import preload_client

                    preload_client.prepare(root)
            if isolated:
                project_client(root)
                if during:
                    during_client(root)
        if replay_tail:
            if not preload:
                raise ValueError("The replay test uses the combined client")
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "replay_tail.py", plugin / "replay_tail.py")
            replace(
                plugin / "__init__.py",
                "    active_files.register()",
                "    active_files.register()\n    from . import replay_tail\n    replay_tail.register()",
            )
            replace(
                root / "ask9.py",
                "args = ap.parse_args()",
                'ap.add_argument("--replay-tail",action="store_true",help="Recompute the last partial prefill chunk on attached-file questions.")\nargs = ap.parse_args()',
            )
            replace(
                root / "ask9.py",
                "    return turns, body",
                """    if args.replay_tail:
        opts=body.get("vllm_xargs",{})
        if not opts.get("rake_suffix") or session.history or args.edit:
            raise ValueError("Replay needs a single question about one attachment")
        opts["rake_replay_tail"]=1
    return turns, body""",
            )
        if extended_chat:
            if not (preload and active_files and (larger_pool or final_refresh)):
                raise ValueError("Expected the 90% worker or the final refresh worker")
            # Only refresh existing paths for a longer chat. Keep the original
            # attachment boundary, prefix matching, and admission rules intact.
            replace(
                root / "swift/rake_swift/active_files.py",
                "16384 <= request.num_prompt_tokens <= 68608",
                "16384 <= request.num_prompt_tokens <= 73728",
            )
        if latest_turn:
            if not (larger_pool and extended_chat):
                raise ValueError("Use the longer 90% chat worker")
            # On subsequent chat messages the client has no file-boundary
            # hint. Ask for a real checkpoint near the end of this prompt.
            replace(
                root / "ask9.py",
                "    if session.prefix and not session.history:\n        from dialog import suffix_length",
                """    if session.prefix and session.history and args.keep_file:
        body["vllm_xargs"]["rake_turn_tail"]=1
    if session.prefix and not session.history:
        from dialog import suffix_length""",
            )
            code = root / "swift/rake_swift/active_files.py"
            replace(
                code,
                "        mark = boundary(request)",
                """        mark = boundary(request)
        args = request.sampling_params.extra_args or {}
        flag = args.get("rake_turn_tail")
        if mark is None and type(flag) is int and flag == 1:
            point = (request.num_prompt_tokens - 1) // UNIT * UNIT
            mark = (1, point)""",
            )
            replace(
                code,
                "Look just before the first question, never inside its continuation.",
                "Find the latest available state up to the requested input boundary.",
            )
        if skip_marker:
            if not latest_turn:
                raise ValueError("Marker exclusion requires the recent chat worker")
            # Only a complete ordinary Qwen thinking marker needs exclusion.
            replace(
                code,
                "def existing(pool, hashes, point, attention, recurrent):",
                """def stable_turn(request):
    marker = (248068, 271, 248069, 271)
    ids = request.prompt_token_ids
    size = request.num_prompt_tokens
    if ids is None or len(ids) != size or tuple(ids[-len(marker):]) != marker:
        return 0
    return (size - len(marker)) // UNIT * UNIT


def existing(pool, hashes, point, attention, recurrent):""",
            )
            replace(
                code,
                """            point = (request.num_prompt_tokens - 1) // UNIT * UNIT
            mark = (1, point)""",
                """            point = stable_turn(request)
            mark = (1, point) if point else None""",
            )
        if cache_lookahead:
            if not skip_marker:
                raise ValueError("Lookahead needs a known chat marker")
            replace(
                code,
                "def stable_turn(request):",
                "def stable_turn(request, lookahead):",
            )
            replace(
                code,
                "return (size - len(marker)) // UNIT * UNIT",
                """if type(lookahead) is not int or lookahead != 1:
        return 0
    return (size - len(marker) - lookahead) // UNIT * UNIT""",
            )
            replace(
                code,
                "            point = stable_turn(request)",
                """            lookahead = pool.num_hash_lookahead_tokens
            point = stable_turn(request, lookahead)
            print("Turn hash lookahead", request.num_prompt_tokens, lookahead, point, flush=True)""",
            )
        if write_turn:
            if not cache_lookahead:
                raise ValueError("Turn writes require the checked one-token lookahead")
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "turn_hint.py", plugin / "turn_hint.py")
            for module in ("junction.py", "file_end.py"):
                replace(
                    plugin / module,
                    "from functools import wraps",
                    "from functools import wraps\nfrom .turn_hint import extra_boundary",
                )
            replace(
                plugin / "junction.py",
                '        suffix = args.get("rake_suffix")',
                """        lookahead = self.kv_cache_manager.block_pool.num_hash_lookahead_tokens
        extra = extra_boundary(request, args, lookahead)
        suffix = extra or args.get("rake_suffix")""",
            )
            replace(
                plugin / "junction.py",
                "            return blocks, found, pos, diverged",
                """            if extra:
                print("Turn checkpoint requested", request.num_prompt_tokens, found, pos, flush=True)
            return blocks, found, pos, diverged""",
            )
            replace(
                plugin / "file_end.py",
                "and 16384 <= request.num_prompt_tokens <= 67584",
                """and (16384 <= request.num_prompt_tokens <= 67584 or
             extra_boundary(request, args, scheduler.kv_cache_manager.block_pool.num_hash_lookahead_tokens))""",
            )
            replace(
                plugin / "file_end.py",
                '    suffix = args.get("rake_suffix")',
                """    extra = extra_boundary(request, args, pool.num_hash_lookahead_tokens)
    suffix = extra or args.get("rake_suffix")""",
            )
            replace(
                plugin / "file_end.py",
                "and 16384 <= n <= 67584",
                "and 16384 <= n <= (73728 if extra else 67584)",
            )
        if final_refresh:
            if not (active_files and preload) or larger_pool:
                raise ValueError(
                    "Final prefill refresh requires the Ready worker at 0.88"
                )
            code = root / "swift/rake_swift/active_files.py"
            replace(
                code,
                "and request.num_prompt_tokens - total_computed_tokens >= 1024",
                "and request.num_prompt_tokens - total_computed_tokens > 0",
            )
            replace(
                code,
                "            for entry in paths:\n                promote(self.block_pool, entry.path)",
                """            moved = [promote(self.block_pool, entry.path) for entry in paths]
            remaining = request.num_prompt_tokens - total_computed_tokens
            if remaining < 1024:
                print("Final prefill refresh", request.num_prompt_tokens,
                      remaining, len(paths), sum(moved),
                      self.block_pool.get_num_free_blocks(), flush=True)""",
            )
        if larger_pool:
            if not preload:
                raise ValueError("This capacity test requires the combined BF16 worker")
            replace(
                root / "swift/launch.sh",
                "RAKE_GPU_FRACTION=0.88",
                "RAKE_GPU_FRACTION=0.90",
            )
        if group_heads:
            if group_heads not in (1, 2) or not larger_pool or not staged:
                raise ValueError("Expected one or two heads on the BF16 90% worker")
            plugin = root / "swift/rake_swift"
            shutil.copyfile(HERE / "head_prefill.py", plugin / "head_prefill.py")
            replace(
                plugin / "mixed.py",
                "        from .staged import eligible, prefill",
                "        from .staged import eligible\n        from .head_prefill import prefill",
            )
            replace(
                plugin / "mixed.py",
                "return prefill(query, kv_cache, m, output, self.scale)",
                f"return prefill(query, kv_cache, m, output, self.scale, group={group_heads})",
            )
        if extra_pool:
            if group_heads != 2 or not larger_pool or not skip_marker:
                raise ValueError("Reassign only the two-head workspace saving")
            replace(
                root / "swift/launch.sh",
                "RAKE_GPU_FRACTION=0.90",
                "RAKE_GPU_FRACTION=0.91",
            )
        if recorded:
            restore_worker(root, recorded)
        else:
            checksum(root)
        shutil.copytree(root, destination)


PROFILES = {
    "reference": {"retain": False},
    "dense": {},
    "draft": {"window": 4096},
    "seven": {
        "window": 0,
        "pages": 7,
        "tail": True,
        "wide": True,
        "midpoint": True,
        "seven": True,
    },
    "split": {"window": 0, "pages": 7, "tail": True, "wide": True, "midpoint": "early"},
    "full": {"window": 0, "tail": True, "wide": True},
    "tail": {"window": 0, "tail": True},
    "wide": {"window": 4096, "tail": True, "wide": True},
}

PROFILES["retained"] = {**PROFILES["seven"], "refresh": "all"}
PROFILES["aligned"] = {**PROFILES["seven"], "refresh": True}
PROFILES["packed"] = {**PROFILES["aligned"], "admission": True, "staged": True}
PROFILES["recent"] = {**PROFILES["aligned"], "recent": True, "staged": True}
PROFILES["memo"] = {**PROFILES["recent"], "memo": True}
PROFILES["followup"] = {**PROFILES["memo"], "followup": True}
PROFILES["int8"] = {
    **PROFILES["memo"],
    "int8": True,
    "pages": 3,
    "wide": False,
    "staged": False,
}
PROFILES["copies"] = {**PROFILES["followup"], "coalesce": True}
PROFILES["copies8"] = {**PROFILES["int8"], "coalesce": True}
PROFILES["edge"] = {**PROFILES["copies"], "file_end": True}
PROFILES["edge8"] = {**PROFILES["copies8"], "file_end": True}
PROFILES["replay"] = {**PROFILES["edge"], "replay_ssm": True, "pages": 5}
PROFILES["replay-eight"] = {**PROFILES["replay"], "replay_ssm": "eight"}
PROFILES["grain"] = {**PROFILES["edge"], "fine_match": True}
PROFILES["rows16"] = {**PROFILES["edge"], "last_rows": True}
PROFILES["output8"] = {**PROFILES["edge8"], "output_rows": True}
PROFILES["offset64"] = dict(PROFILES["edge"])
PROFILES["turns"] = dict(PROFILES["edge"])
PROFILES["dialogue"] = dict(PROFILES["edge"])
PROFILES["offset32"] = dict(PROFILES["grain"])
PROFILES["offset16"] = {**PROFILES["edge"], "fine_match": 16}
PROFILES["history"] = {**PROFILES["edge"], "revisits": True}
PROFILES["resident"] = {**PROFILES["history"], "resident": True, "staged": False}
PROFILES["trio"] = {**PROFILES["resident"], "trio": True}
PROFILES["anchors"] = {**PROFILES["trio"], "anchors": True}
PROFILES["spread"] = {**PROFILES["anchors"], "spread": True}
PROFILES["isolated"] = {**PROFILES["spread"], "isolated": True}
PROFILES["during"] = {**PROFILES["isolated"], "during": True}
PROFILES["projects"] = {**PROFILES["isolated"], "client": True}
PROFILES["projects-during"] = {**PROFILES["during"], "client": True}
PROFILES["span"] = {**PROFILES["edge"], "source_proposals": True}
PROFILES["span8"] = {**PROFILES["edge8"], "source_proposals": True}
PROFILES["backoff"] = {**PROFILES["span"], "backoff": True}
PROFILES["backoff8"] = {**PROFILES["span8"], "backoff": True}
PROFILES["span13"] = {**PROFILES["backoff"], "longer": True}
PROFILES["byte13"] = {**PROFILES["backoff8"], "longer": True}
PROFILES["hint7"] = {**PROFILES["backoff"], "use_hint": True}
PROFILES["steady13"] = {
    **PROFILES["span13"],
    "protect_file": True,
    "active_files": True,
}
PROFILES["protect"] = {**PROFILES["backoff"], "protect_file": True, "client": True}
PROFILES["roots"] = {**PROFILES["protect"], "active_files": True}
PROFILES["focus-pair"] = {**PROFILES["roots"], "expose_pair": True}
PROFILES["focus-fast"] = {
    **PROFILES["steady13"],
    "use_hint": True,
    "expose_pair": True,
    "fast_edit": True,
    "client": True,
}
PROFILES["focus-ready"] = {**PROFILES["focus-fast"], "preload": True}
PROFILES["pool90"] = {**PROFILES["focus-ready"], "larger_pool": True}
PROFILES["head2"] = {**PROFILES["pool90"], "group_heads": 2}
PROFILES["laststep"] = {**PROFILES["focus-ready"], "final_refresh": True}
PROFILES["follow90"] = {**PROFILES["pool90"], "extended_chat": True}
PROFILES["turn90"] = {**PROFILES["follow90"], "latest_turn": True}
PROFILES["prior90"] = {**PROFILES["turn90"], "skip_marker": True}
PROFILES["alignkey"] = {**PROFILES["prior90"], "cache_lookahead": True}
PROFILES["alignwrite"] = {**PROFILES["alignkey"], "write_turn": True}
PROFILES["return91"] = {
    **PROFILES["prior90"],
    "group_heads": 2,
    "extra_pool": True,
}
PROFILES["turn91"] = {**PROFILES["alignwrite"], "group_heads": 2, "extra_pool": True}
PROFILES["recheck"] = {**PROFILES["focus-ready"], "replay_tail": True}
for client, measured in CLIENTS.items():
    PROFILES[client] = {**PROFILES[measured], "client": True}
PROFILES["focus-edit"] = {**PROFILES["backoff"], "client": True}
PROFILES["focus-name"] = {**PROFILES["focus-edit"], "name_cache": True}
PROFILES["within"] = {**PROFILES["copies"], "crossover": True}
PROFILES["within8"] = {**PROFILES["copies8"], "crossover": True}

if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="focus")
    parser.add_argument(
        "--recorded",
        action="store_true",
        help="Restore the measured worker package and verify the saved manifest digest",
    )
    args = parser.parse_args()
    assemble(
        args.destination,
        recorded=args.profile if args.recorded else None,
        **PROFILES[args.profile],
    )
