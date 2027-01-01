"""Build an opt-in chat client on the measured Focus Fast worker."""

import shutil
from pathlib import Path

from longer import change


def prepare(root):
    main = root / "ask9.py"
    here = Path(__file__).resolve().parent
    shutil.copyfile(here / "preload9.py", root / "preload9.py")
    (root / "README.md").rename(root / "FAST.md")
    shutil.copyfile(here / "PRELOAD.md", root / "README.md")
    change(
        main,
        "args = ap.parse_args()",
        """ap.add_argument(
    "--preload", action="store_true",
    help="With --chat and --context, read the file while you type. Sends one extra local request, discarding one token."
)
args = ap.parse_args()
if args.preload and (not args.chat or args.context is None or args.quick):
    ap.error("--preload needs --chat, --context and normal verification.")""",
    )
    change(
        main,
        """def send(prompt):
    entered = time.perf_counter()
    check_server()""",
        """preload = None


def make_request(prompt):""",
    )
    change(
        main,
        '    conn = http.client.HTTPConnection("127.0.0.1", cfg["port"], timeout=900)',
        """    return turns, body


def send(prompt):
    global preload
    entered = time.perf_counter()
    if preload is not None:
        result = preload.finish()
        print(result, file=sys.stderr, flush=True)
        preload = None
    check_server()
    turns, body = make_request(prompt)
    text = []
    conn = http.client.HTTPConnection("127.0.0.1", cfg["port"], timeout=900)""",
    )
    change(main, "    text = []\n    body = {", "    body = {")
    change(
        main,
        """if args.interactive:
    check_server()
    print(""",
        """if args.interactive:
    check_server()
    if args.preload:
        from preload9 import Preload
        _, body = make_request("Read this file.")
        preload = Preload(cfg, body)
        del _, body
        print(
            "Preloading the file with one extra local request. Type your question now.",
            file=sys.stderr,
            flush=True,
        )
    print(""",
    )
    change(
        main,
        """        sys.exit(130)
else:
    send(prompt)""",
        """        sys.exit(130)
    finally:
        if preload is not None:
            preload.close()
else:
    send(prompt)""",
    )
