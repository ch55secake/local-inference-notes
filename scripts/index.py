"""Build the checkout's offline start page from the same data as the ZIP kit."""

import argparse
import re
from pathlib import Path
from urllib.parse import urlsplit

from export_kit import ROOT, overview

# A checkout has sources and setup notes. The export has ready-made ZIPs.
GUIDES = {
    "focus": "CHAT",
    "focus8": "CHAT",
    "focus-edit": "SOURCE-EDITS",
    "focus-name": "START-NAME",
    "focus-pair": "TWO-CHATS",
    "focus-fast": "FAST",
    "focus-ready": "PRELOAD",
    "laststep": "LASTSTEP",
    "prior90": "PRIOR90",
    "pool90": "POOL90",
    "turn91": "TURN91",
    "return91": "RETURN91",
    "projects": "PROJECTS",
    "projects-during": "PROJECTS",
    "copy-repro": "PAGE_COPY",
}


def checkout():
    page = overview(ROOT, "Local copy")
    page = page.replace("focus.html", "midrange/explorer.html").replace(
        "window.html", "context/explorer.html"
    )
    page = re.sub(r'href="(\d\d-[a-z-]+\.pdf)"', r'href="pdf/\1"', page)
    # Link the main calls to action to the export commands in a checkout.
    page = page.replace(
        'href="laststep.zip">Download Last Step',
        'href="README.md#on-the-gpu-host">Set up Last Step',
    ).replace(
        'href="focus8.zip">Optional Focus8',
        'href="midrange/VARIANTS.md#choose-a-client">Optional Focus8',
    )
    for name in ("long", "extended"):
        page = page.replace(
            f'href="{name}.zip"', 'href="context/README.md#installation-and-limits"'
        )
    for name, guide in GUIDES.items():
        page = page.replace(f'href="{name}.zip"', f'href="midrange/{guide}.md"')
    for old, new in (
        ('href="pack_context.py"', 'href="midrange/pack_context.py"'),
        ('href="ORDER.md"', 'href="midrange/ORDER.md"'),
        (
            'href="README.txt">All tools and checksums',
            'href="midrange/VARIANTS.md">Reproduction commands',
        ),
        ('href="ask_history.py" download', 'href="midrange/HISTORY.md"'),
        (
            'href="local-inference-notes.zip">Source ZIP',
            'href="explorer.html">All traces',
        ),
        (
            "Extract into a fresh directory",
            (
                "Export laststep.zip with <code>python3 -SB scripts/export_long.py ../laststep.zip</code> "
                "from the checkout and extract into a fresh directory"
            ),
        ),
    ):
        page = page.replace(old, new)
    page = re.sub(
        r'<p class="sub">The <a href="local-inference-notes\.zip">full archive</a>.*?</p>',
        '<p class="sub">Read the <a href="RESULTS.md">full results</a>, explore the '
        '<a href="explorer.html">original comparisons</a> or '
        '<a href="paper/README.md">rebuild the papers</a>.</p>',
        page,
    )
    for link in re.findall(r'href="([^"]+)"', page):
        uri = urlsplit(link)
        if uri.path:
            target = (ROOT / uri.path).resolve()
            if (
                uri.scheme
                or uri.netloc
                or not target.is_relative_to(ROOT)
                or not target.is_file()
            ):
                raise ValueError(link)
        elif not uri.fragment or f'id="{uri.fragment}"' not in page:
            raise ValueError(link)
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "index.html")
    parser.parse_args().out.write_text(checkout())
