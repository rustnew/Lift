#!/usr/bin/env python3
"""Exercise the generated landing pages in Chromium before publication."""
import argparse
import base64
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import threading
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

from prepare_book import ROOT, STAGE


class BookHandler(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        path = urlsplit(path).path
        return super().translate_path(path.removeprefix("/Lift"))

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-previews", action="store_true")
    parser.add_argument("--url", help="Check a deployed public site instead of starting a local server")
    args = parser.parse_args()
    screenshots = ROOT / "target/site-previews"
    screenshots.mkdir(parents=True, exist_ok=True)
    server = None
    thread = None
    if args.url:
        if urlsplit(args.url).scheme not in ("https", "http") or not urlsplit(args.url).netloc:
            raise ValueError("Expected an HTTP(S) site URL")
        base = args.url.rstrip("/") + "/"
    else:
        handler = partial(BookHandler, directory=str(STAGE / "book"))
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}/Lift/"
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            for size, width, height in (("desktop", 1440, 1000), ("tablet", 820, 1180), ("mobile", 390, 844), ("small", 320, 800)):
                context = browser.new_context(
                    viewport={"width": width, "height": height},
                    reduced_motion="reduce",
                    permissions=["clipboard-read", "clipboard-write"],
                )
                page = context.new_page()
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on("response", lambda response: errors.append(f"HTTP {response.status}: {response.url}") if response.status >= 400 and response.url.startswith(base) else None)
                page.goto(base, wait_until="networkidle")
                expect(page.locator("html")).to_have_attribute("lang", "en")
                expect(page.locator("h1")).to_have_count(1)
                expect(page.locator("#hero-title")).to_be_visible()
                assert page.evaluate("""['body', '.ir-panel', '.terminal', '.example-side', '.scope-card']
                    .every(selector => [...document.querySelectorAll(selector)].every(el => {
                        const rgb = getComputedStyle(el).backgroundColor.match(/[0-9.]+/g).map(Number);
                        return rgb.length === 4 && rgb[3] === 0 ||
                            0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] > 200;
                    }))"""), "Expected light presentation surfaces"
                overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
                if overflow:
                    print(page.evaluate("""[...document.querySelectorAll('main *')]
                        .filter(el => !el.closest('.comparison-wrap, pre') && el.getBoundingClientRect().right > innerWidth)
                        .slice(0, 20).map(el => ({tag:el.tagName, class:el.className,
                            right:el.getBoundingClientRect().right, text:el.textContent.slice(0,80)}))"""), flush=True)
                    page.screenshot(path=str(screenshots / f"overflow-en-{size}.png"), full_page=True)
                    raise AssertionError(f"Horizontal page overflow: en, {width}px")
                tensor = page.locator("#tensor-tab")
                quantum = page.locator("#quantum-tab")
                quantum.click()
                expect(quantum).to_have_attribute("aria-selected", "true")
                expect(page.locator("#quantum-example")).to_be_visible()
                expect(page.locator("#tensor-example")).not_to_be_visible()
                quantum.press("ArrowLeft")
                expect(tensor).to_be_focused()
                expect(page.locator("#tensor-example")).to_be_visible()
                page.locator("[data-copy]").click()
                expect(page.locator("#copy-status")).to_have_text("Commands copied.")
                clipboard = page.evaluate("navigator.clipboard.readText()")
                assert clipboard == page.locator("#install-command").text_content()
                page.evaluate("window.scrollTo(0, 0)")
                page.screenshot(path=str(screenshots / f"en-{size}.png"), full_page=True)
                if args.print_previews and size in ("desktop", "mobile"):
                    preview = page.screenshot(type="jpeg", quality=40)
                    print(f"LIFT_SITE_PREVIEW en-{size} {base64.b64encode(preview).decode()}", flush=True)
                expect(page.locator("a[hreflang=fr], a[lang=fr]")).to_have_count(0)
                page.goto(base)
                page.locator(".doc-card").first.click()
                expect(page.locator("main h1")).to_contain_text("Why I created LIFT")
                page.goto(base)
                page.locator(".nav a[href='introduction.html']").click()
                expect(page.locator("main h1")).to_contain_text("LIFT")
                page.goto(base + "index.html#quick-start")
                expect(page).to_have_url(base + "introduction.html#quick-start")
                assert not errors, f"Browser errors for en/{size}: {errors}"
                context.close()
            # Previously shared URLs must open current English content.
            page = browser.new_page()
            page.goto(base + "fr.html")
            expect(page).to_have_url(base + "index.html")
            expect(page.locator("html")).to_have_attribute("lang", "en")
            page.goto(base + "docs/POURQUOI-LIFT.html")
            expect(page).to_have_url(base + "docs/WHY-LIFT.html")
            page.goto(base + "LIFT_Guide.html")
            expect(page).to_have_url(base + "docs/LIFT_Guide.html")
            page.close()
            context = browser.new_context(java_script_enabled=False)
            page = context.new_page()
            page.goto(base)
            expect(page.locator("#tensor-example")).to_be_visible()
            expect(page.locator("#quantum-example")).to_be_visible()
            expect(page.locator(".doc-card").first).to_be_visible()
            page.goto(base + "fr.html")
            expect(page).to_have_url(base + "index.html")
            context.close()
            browser.close()
        print("Browser checks passed: English at 1440, 820, 390 and 320px; keyboard tabs, clipboard, docs navigation, retired URL redirects and no-JavaScript reading.")
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    main()
