"""Optional browser checks for the standalone page. Requires Playwright and Chromium."""

import os
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    browser = pw.chromium.launch(
        executable_path=os.environ.get("BROWSER_BIN"), headless=True
    )
    for name, w, h in [
        ("wide", 1392, 1000),
        ("phone", 390, 844),
        ("tiny", 320, 735),
        ("mid", 820, 910),
    ]:
        pg = browser.new_page(viewport={"width": w, "height": h})
        errs = []
        pg.on("pageerror", lambda e, errs=errs: errs.append(str(e)))
        pg.on(
            "request",
            lambda r, errs=errs: (
                errs.append(r.url) if r.url.startswith("http") else None
            ),
        )
        pg.context.set_offline(True)
        pg.goto((root / "explorer.html").as_uri())
        pg.locator("#choices button").first.wait_for()
        print(
            name,
            pg.locator("#heading").inner_text(),
            pg.locator("#choices button").count(),
            pg.evaluate("document.body.scrollWidth"),
            errs[:3],
            flush=True,
        )
        pg.screenshot(path=str(work / (name + ".png")))
        if errs:
            raise RuntimeError(errs[0])
        assert pg.locator("#choices button").count() == 24
        assert pg.locator("#plot path").count() == 2
        assert pg.evaluate("document.body.scrollWidth") <= w
        assert pg.locator("#rounds").is_visible()
        assert pg.locator("#blocks .block").count() == 2
        assert pg.locator("#blocks .absent").count() >= 1
        assert pg.locator("#blocks .selected").count() == 2
        info = pg.locator("#cursor").input_value()
        pg.locator("#rounds").screenshot(path=str(work / (name + "-blocks.png")))
        pg.locator("#jump").click()
        assert pg.locator("#cursor").input_value() != info
        pg.locator("#cursor").focus()
        pg.keyboard.press("End")
        assert pg.locator("#blocks .selected").count() == 2
        assert pg.locator("#blocks .selected").first.inner_text() == "stop"
        pg.locator("#next").click()
        assert pg.url.endswith("/2")
        pg.locator("#narrow").check()
        assert pg.locator("#choices button").count() == 6
        assert pg.locator("#difference").is_visible()
        assert pg.locator("#changes .patch-row").count() > 0
        assert pg.evaluate("document.body.scrollWidth") <= w
        pg.locator("#search").fill("missing-string-9")
        assert pg.locator("#empty").is_visible()
        pg.locator("#clear").click()
        for value in pg.locator("#study option").evaluate_all(
            "options=>options.map(o=>o.value)"
        ):
            pg.select_option("#study", value)
            pg.locator("#choices button").first.wait_for()
            length = pg.locator("#choices button").count()
            assert length > 0
            assert pg.locator("#rounds").is_visible() == (
                value
                in (
                    "edits",
                    "prompt",
                    "code",
                    "longer",
                    "shortlist",
                    "six",
                    "eight",
                    "copy",
                    "similar",
                    "longcopy",
                    "single",
                    "wide",
                    "align",
                )
            )
            if value == "copy":
                assert pg.locator("#jump").inner_text().startswith("Next correction")
                pg.locator("#jump").click()
                assert pg.url.endswith("#copy/1/118")
                pg.reload()
                pg.locator("#blocks .emph").first.wait_for()
                assert pg.locator("#cursor").input_value() == "118"
                assert "proposed “7”" in pg.locator("#blocks").inner_text()
                assert "returned “5”" in pg.locator("#blocks").inner_text()
                pg.locator("#jump").click()
                assert pg.url.endswith("#copy/1/119")
            if value == "single":
                pg.locator("#c1").click()
                assert pg.locator("#cursor").input_value() == "183"
                assert pg.locator("#blocks .selected").count() == 2
                assert (
                    len(set(pg.locator("#blocks .selected").all_text_contents())) == 2
                )
                pg.locator("#jump").click()
                pg.locator("#change-token").click()
                assert pg.url.endswith("#single/2/183")
            if value in ("parallel", "proposals", "heads"):
                pg.locator("#narrow").check()
                if pg.locator("#choices button").count():
                    assert pg.locator("#split").is_visible()
                    highlights = pg.locator("#snips mark").all_text_contents()
                    assert len(highlights) == 2 and all(highlights)
                    assert "token" in pg.locator("#common").inner_text()
                    assert pg.evaluate("document.body.scrollWidth") <= w
                pg.locator("#narrow").uncheck()
            if value == "stalls":
                assert pg.locator("#wait-panel").is_visible()
                assert pg.locator("#waits i.idle").count() == 38
                assert "111 major faults" in pg.locator("#waits").inner_text()
                pg.locator("#narrow").check()
                assert pg.locator("#choices button").count() == 2
                pg.locator("#choices button").last.click()
                assert pg.locator("#waits i.idle").count() == 7
                pg.locator("#narrow").uncheck()
            pg.locator("#choices button").last.click()
            assert pg.url.endswith("/" + str(length))
            if value == "command":
                assert not pg.locator("#plot").is_visible()
                assert pg.locator("#clock-bars b").count() == 4
                for key in ("internal", "ms", "first"):
                    button = pg.locator(f'#clock-toggle [data-field="{key}"]')
                    button.click()
                    assert button.get_attribute("aria-pressed") == "true"
                pg.locator("#narrow").check()
                assert pg.locator("#choices button").count() == 6
                pg.locator("#narrow").uncheck()
                pg.locator("#c24").click()
                assert pg.locator("#clock-bars b").first.inner_text() == "77.7 ms"
                assert "495 tokens" in pg.locator("#observation").inner_text()
            else:
                pg.locator("#plot").focus()
                pg.keyboard.press("ArrowLeft")
                assert pg.locator("#plot path").count() == 2
            assert pg.evaluate("document.body.scrollWidth") <= w, (
                name,
                value,
                pg.evaluate("document.body.scrollWidth"),
            )
            assert not errs, errs
        pg.close()
    browser.close()
