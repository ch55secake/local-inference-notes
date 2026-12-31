"""Expose the two measured BF16 proposal rules on one 13-slot server."""

import shutil
from pathlib import Path

from longer import change

HERE = Path(__file__).resolve().parent


def prepare(root):
    plugin = root / "swift/rake_swift"
    router = plugin / "source_proposals.py"
    policy = plugin / "backoff.py"
    lookup = plugin / "rake_align.py"
    change(router, "width in (6, 13)", "width in (7, 13)")
    change(
        router,
        """                active = route_for(getattr(self, "_rake_routes", None), input_batch,
                                   {**kw, "num_speculative_tokens": 13})
                if active:
                    active.neural += 1""",
        """                for width in (7, 13):
                    active = route_for(getattr(self, "_rake_routes", None), input_batch,
                                       {**kw, "num_speculative_tokens": width})
                    if active:
                        active.neural += 1
                        break""",
    )
    change(policy, "Thirteen uses lookup.", "Seven and thirteen use lookup.")
    change(policy, "and width == 13", "and width in (7, 13)")
    change(policy, "advance > 14", "advance > width + 1")
    # The 13-wide launch is the original source rule. Passing a constexpr
    # vocabulary of zero makes every prediction ineligible in both kernels.
    change(
        lookup,
        '        hint = kwargs["rake_hint"]',
        """        hint = kwargs["rake_hint"]
        hint_vocab = self.hint_vocab if kwargs.get("num_speculative_tokens") == 7 else 0""",
    )
    change(lookup, "            self.hint_vocab,", "            hint_vocab,", 2)

    ask = root / "ask9.py"
    change(
        ask,
        "Defaults to seven proposals with a neural fallback.",
        "Default 7 uses a neural hint. With --drafts 13 copy a longer span. Both can fall back to neural drafting.",
    )
    change(
        ask,
        'if args.drafts not in (None,"6","7"):',
        'if args.drafts not in (None,"7","13"):',
    )
    change(
        ask, "supports six or seven proposals.", "supports seven or thirteen proposals."
    )
    change(
        ask,
        "args = ap.parse_args()",
        """args = ap.parse_args()
if args.drafts == "13" and not args.source_drafts:
    ap.error("Use --drafts 13 with --source-drafts on an edit.")
if args.edit and args.context is not None:
    args.keep_file = True""",
    )
    change(
        ask,
        'if args.keep_file and cfg.get("active_files") is not True:',
        """if cfg.get("fast_edit") is not True:
    ap.error("Start the matching Focus Fast server.")
if args.keep_file and cfg.get("active_files") is not True:""",
    )
    change(
        root / "serve.sh",
        'data["active_files"]=True',
        'data["active_files"]=True\n        data["fast_edit"]=True',
    )
    example = root / "try_edit.py"
    change(
        example,
        "def run(name, n, task, slot, turn, mode):",
        "def run(name, n, task, slot, turn, mode, width=7):",
    )
    change(
        example,
        '        cmd.append("--source-drafts")',
        '        cmd.extend(["--source-drafts", "--drafts", str(width)])',
    )
    change(
        example,
        "    args = p.parse_args()",
        """    p.add_argument("--drafts",type=int,choices=(7,13),default=7)
    args = p.parse_args()""",
    )
    change(
        example,
        'run(args.name, n, task, 0, 0, "source")',
        'run(args.name, n, task, 0, 0, "source", args.drafts)',
    )
    change(
        example,
        "run(args.name, n, task, slot, turn, mode)",
        "run(args.name, n, task, slot, turn, mode, args.drafts)",
    )
    # Keep a single self-contained set of instructions for this worker.
    (root / "SOURCE-EDITS.md").unlink()
    shutil.copyfile(HERE / "FAST.md", root / "README.md")
