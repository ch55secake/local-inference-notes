"""Exercise every offline explorer state in Chromium at two display widths."""

import argparse
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent


def check(browser, file, capture):
    errors = []
    page = browser.new_page(viewport={"width": 1200, "height": 880}, offline=True)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(file.as_uri())
    assert page.evaluate(
        "Array.from(document.links).every(a => a.hash && document.querySelector(a.hash))"
    )
    assert page.locator("#revision option").count() == 12
    for width in (1200, 385):
        page.set_viewport_size({"width": width, "height": 880})
        for n in (32768, 49152, 65536):
            page.locator(f'button[data-size="{n}"]').click()
            assert page.locator('button[aria-pressed="true"]').count() == 1
            assert page.locator("#comparison tbody tr").count() == 6
            assert str(format(n - 1, ",")) in page.locator("#comparison").inner_text()
            assert page.locator("#file-trace tbody tr").count() == 9
            for field in ("greedy_tps", "sampled_tps", "tps"):
                page.locator("#temperature").select_option(field)
                assert page.locator("#rates .row").count() >= 2
                assert (
                    "12 replies" if field == "tps" else "6 replies"
                ) in page.locator("#rates").inner_text()
                assert page.evaluate("document.body.scrollWidth") <= width
            assert page.locator("#accuracy tbody tr").count() == 2
            assert page.locator("#rates .row").count() == 3
            page.locator("#copy-panel").evaluate("(p) => p.open=true")
            for mode in ("copies8", "copies"):
                page.locator("#layout").select_option(mode)
                assert page.locator("#copy-cost tbody tr").count() >= 1
                assert (
                    "1,152-token" if mode == "copies8" else "576-token"
                ) in page.locator("#copy-cost").inner_text()
                assert page.evaluate("document.body.scrollWidth") <= width
            page.locator("#copy-panel").evaluate("(p) => p.open=false")
            page.locator("#end-panel").evaluate("(p) => p.open=true")
            assert page.locator("#end-cache option").count() >= 1
            for cache in page.locator("#end-cache option").all_text_contents():
                page.locator("#end-cache").select_option(cache)
                assert page.locator("#end-file option").count() == 4
                for position in ("3", "2", "1", "0"):
                    page.locator("#end-file").select_option(position)
                    assert page.locator("#checkpoint tbody tr").count() == 3
                    assert (
                        page.locator("#checkpoint .number")
                        .inner_text()
                        .replace(",", "")
                        .isdigit()
                    )
                    assert page.evaluate("document.body.scrollWidth") <= width
            page.locator("#end-panel").evaluate("(p) => p.open=false")
            if not page.locator("#offsets").evaluate("(p) => p.hidden"):
                page.locator("#offsets").evaluate("(p) => p.open=true")
                for label in ("willow", "amber", "iris"):
                    page.locator("#offset-kind").select_option(label)
                    assert page.locator("#offset-step option").count() == 16
                    for edit in (1, 8, 16):
                        page.locator("#offset-step").select_option(str(edit))
                        assert page.locator("#offset-plot tbody tr").count() == 3
                        assert page.locator("#offset-plot .bar").count() == 3
                        assert (
                            f"revision {edit}"
                            in page.locator("#offset-plot .eyebrow")
                            .inner_text()
                            .lower()
                        )
                        assert page.evaluate("document.body.scrollWidth") <= width
                page.locator("#offsets").evaluate("(p) => p.open=false")
            if not page.locator("#name-cache").evaluate("(x) => x.hidden"):
                panel = page.locator("#name-cache")
                panel.evaluate("(p) => p.open=true")
                for value, delta in (
                    ("0", "89.0"),
                    ("32768", "68.5"),
                    ("49152", "90.0"),
                    ("65536", "115.5"),
                ):
                    page.locator("#name-length").select_option(value)
                    assert delta + " ms" in page.locator("#name-reuse").inner_text()
                    assert page.locator("#name-reuse tbody tr").count() == 3
                    assert page.evaluate("document.body.scrollWidth") <= width
                panel.evaluate("(p) => p.open=false")
            if not page.locator("#one-token").evaluate("(x) => x.hidden"):
                page.locator("#one-token").evaluate("(p) => p.open=true")
                assert page.locator("#piece-case option").count() == 24
                for i in range(24):
                    page.locator("#piece-case").select_option(str(i))
                    assert page.locator("#piece-view code").count() == 4
                    assert "23" in page.locator("#piece-result").inner_text()
                    assert "24 times" in page.locator("#piece-control").inner_text()
                    assert page.evaluate("document.body.scrollWidth") <= width
                page.locator("#one-token").evaluate("(p) => p.open=false")
            if not page.locator("#dialogue").evaluate("(x) => x.hidden"):
                pane = page.locator("#dialogue")
                pane.evaluate("(p)=>p.open=true")
                assert page.locator("#dialogue-pick option").count() == 8
                for i in (0, 4, 7):
                    page.locator("#dialogue-pick").select_option(str(i))
                    assert page.locator("#dialogue-view code").count() == 4
                    pane.locator("details").first.evaluate("(p)=>p.open=true")
                    assert page.locator("#dialogue-view pre").first.inner_text().strip()
                    assert page.evaluate("document.body.scrollWidth") <= width
                pane.evaluate("(p)=>p.open=false")
            if not page.locator("#file-priority").evaluate("(x) => x.hidden"):
                pane = page.locator("#file-priority")
                pane.evaluate("(p) => p.open=true")
                for i in range(page.locator("#priority-size option").count()):
                    page.locator("#priority-size").select_option(str(i))
                    assert page.locator(
                        "#priority-size option:checked"
                    ).inner_text() in ("49K", "65K")
                    buttons = page.locator("#priority-grid button")
                    assert buttons.count() == 16
                    for k in (0, 7, 15):
                        buttons.nth(k).click()
                        assert buttons.nth(k).get_attribute("aria-pressed") == "true"
                        assert page.locator("#priority-detail tbody tr").count() == 4
                        assert page.evaluate("document.body.scrollWidth") <= width
                if capture:
                    pane.screenshot(path=str(capture / f"priority-{width}.png"))
                pane.evaluate("(p) => p.open=false")
            if not page.locator("#two-files").evaluate("(x) => x.hidden"):
                pane = page.locator("#two-files")
                pane.evaluate("(p) => p.open=true")
                for i in range(page.locator("#terminal-block option").count()):
                    page.locator("#terminal-block").select_option(str(i))
                    assert page.locator("#two-results tbody tr").count() == 8
                    assert "undefined" not in pane.inner_text()
                    assert page.evaluate("document.body.scrollWidth") <= width
                pane.evaluate("(p) => p.open=false")
            if not page.locator("#chat").evaluate("(x) => x.hidden"):
                page.locator("#chat").evaluate("(p) => p.open=true")
                assert page.locator("#chat-task option").count() == 8
                for task in ("summary", "code", "migration", "design"):
                    page.locator("#chat-task").select_option(task)
                    assert page.locator("#chat-plot tbody tr").count() == 2
                    assert page.locator("#chat-plot .bar").count() == 2
                    assert (
                        "Across 8 questions" in page.locator("#chat-plot").inner_text()
                    )
                    assert page.evaluate("document.body.scrollWidth") <= width
                if capture:
                    page.locator("#chat").screenshot(
                        path=str(capture / f"chat-{width}.png")
                    )
                page.locator("#chat").evaluate("(p) => p.open=false")
            if not page.locator("#function-start").evaluate("(x) => x.hidden"):
                for key in page.locator("#opening-set option").evaluate_all(
                    "(opts)=>opts.map(x=>x.value)"
                ):
                    page.locator("#opening-set").select_option(key)
                    for focus in (
                        "all",
                        "loss",
                        "both",
                        "emitted",
                        "same",
                        "one",
                        "gain",
                    ):
                        page.locator("#opening-filter").select_option(focus)
                        opts = page.locator("#opening-case option")
                        assert page.locator("#opening-summary tbody tr").count() == 5
                        if focus == "all":
                            assert opts.count() == (36 if key == "pilot" else 72)
                        if key in ("fast", "name") and focus in ("one", "same"):
                            assert opts.count() == (13 if focus == "one" else 10)
                        if opts.count():
                            page.locator("#opening-case").select_option(
                                opts.last.get_attribute("value")
                            )
                            assert (
                                page.locator("#opening-card .outputs .row").count() == 2
                            )
                            assert (
                                page.locator("#opening-card .source-hunk").count() >= 1
                            )
                            assert page.locator("#opening-card script").count() == 0
                        else:
                            assert page.locator("#opening-case").is_disabled()
                        assert page.evaluate("document.body.scrollWidth") <= width
                    page.locator("#opening-filter").select_option("all")
                    if capture and n == 65536:
                        page.locator("#opening-case").select_option(index=1)
                        page.locator("#function-start").screenshot(
                            path=str(capture / f"opening-{key}-{width}.png")
                        )
            punctuation = page.locator("#punctuation")
            if not punctuation.evaluate("(x) => x.hidden"):
                punctuation.evaluate("(x) => x.open=true")
                assert page.locator("#frames tbody tr").count() == 6
                assert page.evaluate("document.body.scrollWidth") <= width
                punctuation.evaluate("(x) => x.open=false")
            sessions = page.locator("#edit-sessions")
            if not sessions.evaluate("(x) => x.hidden"):
                sessions.evaluate("(x) => x.open=true")
                for block in ("0", "1"):
                    page.locator("#session-order").select_option(block)
                    values = set()
                    for cost in ("commands", "edits", "elapsed"):
                        page.locator("#session-cost").select_option(cost)
                        assert page.locator("#session-result tbody tr").count() == 5
                        assert page.locator("#session-result .bar").count() == 2
                        assert page.evaluate("document.body.scrollWidth") <= width
                        values.add(page.locator("#session-result .pair").inner_text())
                    assert len(values) == 3
                if capture and n == 65536:
                    sessions.screenshot(path=str(capture / f"sessions-{width}.png"))
                sessions.evaluate("(x) => x.open=false")
            runs = page.locator("#draft-arm option").evaluate_all(
                "(items)=>items.map(o=>o.value)"
            )
            assert "span" in runs
            if "span13" in runs:
                page.locator("#draft-arm").select_option("span13")
                page.locator("#draft-band").select_option("65536")
                page.locator("#draft-filter").select_option("all")
                assert page.locator("#draft-cost table tr").last.locator(
                    "td"
                ).all_text_contents() == ["Full reloads", "8", "6"]
            for run in runs:
                page.locator("#draft-arm").select_option(run)
                page.locator("#draft-filter").select_option("all")
                page.locator("#draft-band").select_option("0")
                assert page.locator("#draft-case option").count() == (
                    36 if run.startswith("terminal") else 72
                )
                assert page.evaluate("document.body.scrollWidth") <= width
                page.locator("#draft-band").select_option(str(n))
                for group in ("exact", "other", "all"):
                    page.locator("#draft-filter").select_option(group)
                    choices = page.locator("#draft-case option")
                    if group == "all":
                        assert choices.count() == (
                            12 if run.startswith("terminal") else 24
                        )
                    if choices.count():
                        page.locator("#draft-case").select_option(
                            index=choices.count() - 1
                        )
                        assert page.locator("#draft-table tbody tr").count() == (
                            5 if run.startswith("terminal") else 7
                        )
                        assert page.locator("#draft-cost .bar").count() == 2
                        assert page.evaluate("document.body.scrollWidth") <= width
                    else:
                        assert page.locator("#draft-case").is_disabled()
            if capture and n == 49152:
                page.locator("#draft-arm").select_option("span")
                page.locator("#draft-case").select_option("49152-06-encode")
                page.locator("#drafts").screenshot(
                    path=str(capture / f"drafts-{width}.png")
                )
            page.locator("#terminal").evaluate("(p) => p.open=true")
            for app in ("focus", "focus8"):
                page.locator("#terminal-app").select_option(app)
                cmd = page.locator("#demo-command").inner_text()
                assert f"~/qwen35/{app} " in cmd and f"--size {n}" in cmd
                for mode in ("reuse", "delays"):
                    page.locator("#terminal-mode").select_option(mode)
                    panel = page.locator("#terminal-result")
                    assert panel.locator("tbody tr").count() == 5
                    assert panel.locator("tr.hot td").first.inner_text() == "Late edit"
                    columns = (
                        ["First token", "First text"]
                        if mode == "delays"
                        else ["Input", "Reused"]
                    )
                    assert panel.locator("thead th").all_text_contents() == [
                        "Step",
                        "Ticket",
                        *columns,
                    ]
                    assert page.evaluate("document.body.scrollWidth") <= width
            page.locator("#terminal").evaluate("(p) => p.open=false")
            for mode in ("single", "chat", "both"):
                page.locator("#history").select_option(mode)
                assert page.locator("#tokens tbody tr").count() == 4
                expected = "of 16" if mode == "both" else "of 8"
                assert expected in page.locator("#tokens .number").inner_text()
                assert page.evaluate("document.body.scrollWidth") <= width
            for offset in ("7", "4", "1"):
                page.locator("#source").select_option(offset)
                assert "tokens" in page.locator("#description").inner_text()
                assert "restoring" in page.locator("#edit").inner_text().lower()
                assert page.evaluate("document.body.scrollWidth") <= width
            page.locator("details").first.locator("summary").click()
            assert page.locator("#combined tbody tr").count() == 4
            assert page.locator("#combined").is_visible()
            assert page.evaluate("document.body.scrollWidth") <= width
            page.locator("details").first.locator("summary").click()
        for key in ("0", "1", "2"):
            page.locator("#pack").select_option(key)
            assert page.locator("#score tbody tr").count() == 5
            assert "of 24" in page.locator("#score").inner_text()
            assert page.evaluate("document.body.scrollWidth") <= width
        for group in ("examples", "transfer"):
            for size in ("32768", "65536", "pooled"):
                page.locator("#outputs").select_option(f"{group}_{size}")
                assert page.locator("#delivery tbody tr").count() == 6
                assert (
                    "48 attempts" if size == "pooled" else "24 attempts"
                ) == page.locator("#delivery thead th").first.text_content()
                assert page.evaluate("document.body.scrollWidth") <= width
        for key in ("hits", "time"):
            page.locator("#unit").select_option(key)
            options = page.locator("#compare option").all_text_contents()
            assert options[:2] == ["Original", "Earlier tuning"]
            for n in reversed(range(len(options))):
                baseline = str(
                    page.locator("#compare option").nth(n).get_attribute("value")
                )
                page.locator("#compare").select_option(baseline)
                assert page.locator("#visit tbody tr").count() == 8
                assert page.locator("#visit thead th").all_text_contents() == [
                    "Visit · file · size",
                    "Tuned" if baseline == "1" else options[n],
                    "Focus",
                    "Focus8",
                ]
                assert page.evaluate("document.body.scrollWidth") <= width
            assert "65,536" in page.locator("#visit").inner_text()
            assert page.evaluate("document.body.scrollWidth") <= width
        if not page.locator("#control").evaluate("p => p.hidden"):
            page.locator("#control").evaluate("p => p.open=true")
            for pattern in ("cycle", "mixed"):
                page.locator("#pattern").select_option(pattern)
                cells = page.locator("#control-power tbody tr").nth(2).locator("td")
                assert cells.all_text_contents() == [
                    "Board energy",
                    *(
                        ["10.87 Wh", "3.72 Wh"]
                        if pattern == "cycle"
                        else ["6.25 Wh", "3.66 Wh"]
                    ),
                ]
                assert (
                    page.locator("#control-power tbody tr")
                    .nth(4)
                    .inner_text()
                    .endswith("65%" if pattern == "cycle" else "67%")
                )
                for metric in ("total_ms", "first_ms", "reused"):
                    page.locator("#control-metric").select_option(metric)
                    assert page.locator("#control-summary .bar").count() == 2
                    assert page.locator("#control-steps tbody tr").count() == 9
                    assert (
                        page.locator("#control-steps tbody").inner_text().count("open")
                        == 3
                    )
                    assert page.evaluate("document.body.scrollWidth") <= width
            page.locator("#control").evaluate("p => p.open=false")
        if not page.locator("#projects").evaluate("p => p.hidden"):
            page.locator("#projects").evaluate("p => p.open=true")
            assert page.locator("#project-time tbody tr").nth(2).locator(
                "td"
            ).all_text_contents() == ["Elapsed", "255.99 s", "294.80 s", "127.33 s"]
            for part, count in (
                ("return", 6),
                ("2", 3),
                ("3", 3),
                ("1", 3),
                ("all", 9),
            ):
                page.locator("#project-part").select_option(part)
                for metric in ("total_ms", "first_ms", "reused"):
                    page.locator("#project-metric").select_option(metric)
                    assert page.locator("#project-steps tbody tr").count() == 9
                    assert page.locator("#project-steps tr.hot").count() == count
                    assert page.locator("#project-summary .bar").count() == 3
                    assert (
                        page.locator("#project-summary b").all_text_contents()
                        == page.locator("#project-steps tfoot tr")
                        .first.locator("td")
                        .all_text_contents()[1:]
                    )
                    assert (
                        page.locator("#project-steps tfoot tr")
                        .last.inner_text()
                        .count(f"/{count}")
                        == 3
                    )
                    assert page.evaluate("document.body.scrollWidth") <= width
            if capture:
                page.locator("#project-part").select_option("return")
                page.locator("#project-metric").select_option("total_ms")
                page.locator("#projects").screenshot(
                    path=str(capture / f"projects-{width}.png")
                )
            page.locator("#projects").evaluate("p => p.open=false")
        if not page.locator("#project-client").evaluate("p => p.hidden"):
            panel = page.locator("#project-client")
            panel.evaluate("p => p.open=true")
            for policy in page.locator("#client-policy option").all_text_contents():
                page.locator("#client-policy").select_option(label=policy)
                assert (
                    f"--checkpoints {policy.lower()}"
                    in page.locator("#project-example").inner_text()
                )
                for mode in ("latency", "cache", "command"):
                    page.locator("#client-show").select_option(mode)
                    assert panel.locator("tbody tr").count() == 9
                    assert panel.locator("tr.hot").count() == 3
                    assert page.evaluate("document.body.scrollWidth") <= width
            if capture:
                page.locator("#client-show").select_option("latency")
                panel.screenshot(path=str(capture / f"projects-client-{width}.png"))
            panel.evaluate("p => p.open=false")
        if not page.locator("#spread").evaluate("p => p.hidden"):
            page.locator("#spread").evaluate("p => p.open=true")
            for part in ("1", "3", "2"):
                page.locator("#shift-stage").select_option(part)
                for metric in ("reused", "first_ms", "total_ms"):
                    page.locator("#shift-metric").select_option(metric)
                    count = page.locator("#shift-table tbody tr").count()
                    assert count in (3, 6, 9)
                    assert page.locator("#shift-table .meter i").count() == count * 3
                    assert (
                        page.locator("#shift-table tfoot tr")
                        .last.inner_text()
                        .count(f"/{count}")
                        == 3
                    )
                    assert page.evaluate("document.body.scrollWidth") <= width
                    assert page.locator("#shift-table .meter span").evaluate_all(
                        "xs=>xs.every(x=>parseFloat(x.style.width)>=0 && parseFloat(x.style.width)<=100)"
                    )
            if capture:
                page.locator("#spread").screenshot(
                    path=str(capture / f"spread-{width}.png")
                )
            page.locator("#spread").evaluate("p => p.open=false")
        for name, prefix, policies in (("spread", "shift", 3), ("during", "live", 2)):
            experiment = page.locator("#" + name)
            if experiment.evaluate("p => p.hidden"):
                continue
            experiment.evaluate("p=>p.open=true")
            selector = page.locator(f"#{prefix}-block")
            result = page.locator(f"#{prefix}-table")
            totals = page.locator(f"#{prefix}-time")
            clocks = selector.locator("option").count() - 1
            assert clocks in (1, 2, 3)
            for block in range(clocks, -1, -1):
                selector.select_option(index=block)
                n = 3 if block else 3 * clocks
                assert result.locator("tbody tr").count() == n
                assert totals.locator("tbody tr").count() == 4
                assert totals.locator("tbody td").count() == 4 * (1 + policies)
                assert (
                    totals.locator("thead th").first.inner_text().lower()
                    == f"{n * 3} visits"
                )
                assert (
                    totals.locator("tbody tr").last.inner_text().count("Wh") == policies
                )
                for mode, metric in (
                    ("1", "reused"),
                    ("3", "first_ms"),
                    ("2", "total_ms"),
                ):
                    page.locator(f"#{prefix}-stage").select_option(mode)
                    page.locator(f"#{prefix}-metric").select_option(metric)
                    assert result.locator(".meter i").count() == n * policies
                    assert page.evaluate("document.body.scrollWidth") <= width
            if capture:
                experiment.screenshot(path=str(capture / f"{name}-{width}.png"))
            experiment.evaluate("p=>p.open=false")
        for idx in range(12):
            page.locator("#revision").select_option(str(idx))
            assert page.locator("#trace tr.hot td").first.inner_text() == str(idx + 1)
            assert page.evaluate("document.body.scrollWidth") <= width
        text = page.locator("main").inner_text()
        assert not any(term in text for term in ("NaN", "undefined", "{{data}}"))
        if capture:
            page.locator("#revision").select_option("10")
            page.evaluate("window.scrollTo(0, 0)")
            page.screenshot(path=str(capture / f"preview-{width}.png"), full_page=True)
    if "terminal13" in runs:
        for width in (1200, 385):
            page.set_viewport_size({"width": width, "height": 880})
            page.goto(file.as_uri() + "?run=terminal13&band=49152#drafts")
            assert page.locator("#draft-arm").input_value() == "terminal13"
            assert page.locator("#draft-band").input_value() == "49152"
            page.locator("#draft-case").select_option("49152-shift_trial.design")
            page.locator("#draft-difference").evaluate("el=>el.open=true")
            detail = page.locator("#draft-text")
            assert detail.locator("pre").count() == 3
            assert "DURING_SEEDS" in detail.inner_text()
            assert "Difference from the reference" in detail.inner_text()
            assert page.evaluate("document.body.scrollWidth") <= width
            if capture:
                detail.screenshot(path=str(capture / f"terminal-diff-{width}.png"))
            page.locator("#draft-filter").select_option("exact")
            assert "Exact match" in detail.inner_text()
            assert detail.locator("pre").count() == 1
            page.goto(file.as_uri())
    assert not errors, errors
    print(
        "Lengths, follow-ups, sources, edits, switches and revisions passed at both widths."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", nargs="?", type=Path, default=HERE / "explorer.html")
    p.add_argument("--capture", type=Path)
    options = p.parse_args()
    with sync_playwright() as pw:
        client = pw.chromium.launch(
            executable_path=os.environ.get("BROWSER_BIN"),
            args=["--disable-background-networking"],
        )
        try:
            check(client, options.file.resolve(), options.capture)
        finally:
            client.close()
