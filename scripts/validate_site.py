#!/usr/bin/env python3
"""Exercise the generated landing pages in Chromium before publication."""
import argparse
import base64
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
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
    args = parser.parse_args()
    screenshots = ROOT / "target/site-previews"
    screenshots.mkdir(parents=True, exist_ok=True)
    handler = partial(BookHandler, directory=str(STAGE / "book"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}/Lift/"
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            for language, filename in (("en", "index.html"), ("fr", "fr.html")):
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
                    page.goto(base + filename, wait_until="networkidle")
                    expect(page.locator("html")).to_have_attribute("lang", language)
                    expect(page.locator("h1")).to_have_count(1)
                    expect(page.locator("#hero-title")).to_be_visible()
                    overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
                    if overflow:
                        print(page.evaluate("""[...document.querySelectorAll('main *')]
                            .filter(el => !el.closest('.comparison-wrap, pre') && el.getBoundingClientRect().right > innerWidth)
                            .slice(0, 20).map(el => ({tag:el.tagName, class:el.className,
                                right:el.getBoundingClientRect().right, text:el.textContent.slice(0,80)}))"""), flush=True)
                        page.screenshot(path=str(screenshots / f"overflow-{language}-{size}.png"), full_page=True)
                        raise AssertionError(f"Horizontal page overflow: {language}, {width}px")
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
                    expect(page.locator("#copy-status")).to_have_text("Commands copied." if language == "en" else "Commandes copiées.")
                    clipboard = page.evaluate("navigator.clipboard.readText()")
                    assert clipboard == page.locator("#install-command").text_content()
                    page.evaluate("window.scrollTo(0, 0)")
                    page.screenshot(path=str(screenshots / f"{language}-{size}.png"), full_page=True)
                    if args.print_previews and (language, size) in (("en", "desktop"), ("fr", "mobile")):
                        preview = page.screenshot(type="jpeg", quality=40)
                        print(f"LIFT_SITE_PREVIEW {language}-{size} {base64.b64encode(preview).decode()}", flush=True)
                    page.locator(".lang").click()
                    expect(page.locator("html")).to_have_attribute("lang", "fr" if language == "en" else "en")
                    page.goto(base + filename)
                    page.locator(".doc-card").first.click()
                    expect(page.locator("main h1")).to_contain_text("Why I created LIFT" if language == "en" else "Pourquoi j’ai créé LIFT")
                    page.goto(base + filename)
                    page.locator(".nav a[href='introduction.html']").click()
                    expect(page.locator("main h1")).to_contain_text("LIFT")
                    page.goto(base + "index.html#quick-start")
                    expect(page).to_have_url(base + "introduction.html#quick-start")
                    assert not errors, f"Browser errors for {language}/{size}: {errors}"
                    context.close()
            for filename in ("index.html", "fr.html"):
                context = browser.new_context(java_script_enabled=False)
                page = context.new_page()
                page.goto(base + filename)
                expect(page.locator("#tensor-example")).to_be_visible()
                expect(page.locator("#quantum-example")).to_be_visible()
                expect(page.locator(".doc-card").first).to_be_visible()
                context.close()
            browser.close()
        print("Browser checks passed: EN/FR at 1440, 820, 390 and 320px; keyboard tabs, clipboard, language/docs navigation, legacy links and no-JavaScript reading.")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == "__main__":
    main()
