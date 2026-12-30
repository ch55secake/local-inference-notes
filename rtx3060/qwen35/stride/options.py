"""Add a client option in the isolated eight-draft copy only."""

EDIT_SUFFIX = (
    " Return the entire edited Python function exactly, including its signature and any comments."
    " Keep all other text, blank lines and indentation unchanged. No code fences or prose."
)


def add_options(dest, replace):
    # A disk-contended cold start in our low-priority scope took over 15 minutes.
    replace(
        dest / "ask9.py", "0 if args.no_wait else 900", "0 if args.no_wait else 1800"
    )
    replace(dest / "status9.py", "900 if args.wait else 0", "1800 if args.wait else 0")
    replace(dest / "ask9.py", "type=int, default=1536", "type=int, default=None")
    replace(dest / "ask9.py", "type=float, default=0.7", "type=float, default=None")
    replace(
        dest / "serve.sh",
        '        data["paths"]=ready9.MODES',
        '        data["paths"]=ready9.MODES\n        data["draft_lengths"]=[2,4,6,8]',
    )
    replace(
        dest / "ask9.py",
        "args = ap.parse_args()",
        """ap.add_argument(
    "--drafts", choices=["2","4","6","8","auto"],
    help="Single-stream draft length. Default 4. Auto uses recent acceptance. Incompatible with --quick."
)
ap.add_argument(
    "--edit", metavar="INSTRUCTION",
    help="Read one Python function from stdin, put this instruction last and print a suggestion. Defaults to six drafts, temperature zero and 768 output tokens."
)
args = ap.parse_args()
if args.edit is not None:
    if not args.edit.strip() or args.quick or args.write or args.interactive:
        ap.error("Provide a nonempty --edit instruction without --quick, --write or --interactive.")
    args.drafts = args.drafts or "6"
if args.temperature is None:
    args.temperature = 0 if args.edit else 0.7
if args.max_tokens is None:
    args.max_tokens = 768 if args.edit else 1536
if args.drafts and args.quick:
    ap.error("Use --drafts only with normal verification.")""",
    )
    replace(
        dest / "ask9.py",
        "    prompt = sys.stdin.read().strip()",
        """    raw = sys.stdin.read()
    prompt = raw.strip()
    if args.edit and prompt:
        prompt = raw.strip("\\r\\n") + "\\n\\n" + args.edit.strip() + """
        + repr(EDIT_SUFFIX),
    )
    replace(
        dest / "ask9.py",
        "if args.quick:\n    if cfg.get",
        """if args.drafts and cfg.get("draft_lengths") != [2,4,6,8]:
    ap.error("This endpoint does not advertise adjustable draft lengths.")
if args.quick:
    if cfg.get""",
    )
    replace(
        dest / "ask9.py",
        '    body.update(ready9.options(mode, legacy="runtime" not in cfg))',
        """    body.update(ready9.options(mode, legacy="runtime" not in cfg))
    if args.drafts:
        steps = -1 if args.drafts=="auto" else int(args.drafts)
        body["vllm_xargs"]={"rake_steps":steps}""",
    )
