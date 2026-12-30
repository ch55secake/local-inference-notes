"""Exercise the offline comparison in an installed Chromium, with networking off."""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent


def check(browser):
    errors = []
    page = browser.new_page(viewport={"width": 1180, "height": 850}, offline=True)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto((HERE / "explorer.html").as_uri())
    lengths = page.locator("option").evaluate_all("items=>items.map(item=>item.value)")
    assert list(map(int, lengths)) == [3072, 8192, 16384, 32768, 65536, 130048, 260096]
    for width in (1180, 390):
        page.set_viewport_size({"width": width, "height": 840})
        for tab in ("reuse", "chat", "context"):
            page.locator(f'[data-tab="{tab}"]').click()
            assert page.locator('nav button[aria-pressed="true"]').count() == 1
            assert page.locator(".metric").count() == 3
            assert page.evaluate("document.body.scrollWidth") <= width
            if tab == "context":
                for n in lengths:
                    page.locator("#size").select_option(n)
                    assert page.locator("tr.hot").count() == 1
                    assert page.locator(".metric").count() == 3
                    assert "undefined" not in page.locator("main").inner_text()
                    assert page.evaluate("document.body.scrollWidth") <= width
            if tab == "reuse":
                assert page.locator("tbody tr").count() == 12
                assert "2 → 12" in page.locator("main").inner_text()
    assert not errors, errors
    print("Seven lengths and three views passed at desktop and phone widths.")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.environ.get("BROWSER_BIN"),
            args=["--disable-background-networking"],
        )
        try:
            check(browser)
        finally:
            browser.close()
