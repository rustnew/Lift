#!/usr/bin/env python3
"""Stage the book with repository-relative documentation paths and check links."""
from pathlib import Path
from html.parser import HTMLParser
import argparse
from concurrent.futures import ThreadPoolExecutor
import html
import hashlib
import os
import re
import shutil
import time
import tomllib
from urllib.parse import quote, unquote, urlsplit
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "target/book-staging"
EDIT_URL = "https://github.com/rustnew/Lift/edit/main/"


def prepare():
    STAGE.mkdir(parents=True, exist_ok=True)
    source = STAGE / "src"
    if source.exists():
        shutil.rmtree(source)  # generated staging tree, never repository sources
    source.mkdir()
    shutil.copy2(ROOT / "book/book.toml", STAGE / "book.toml")
    summary = (ROOT / "book/src/SUMMARY.md").read_text()
    (source / "SUMMARY.md").write_text(summary.replace("(README.md)", "(introduction.md)"))
    shutil.copytree(ROOT / "docs", source / "docs")
    for name in ["README.md", "CHANGELOG.md", "CONTRIBUTING.md", "LICENSE", "CODE_OF_CONDUCT.md", "SECURITY.md"]:
        shutil.copy2(ROOT / name, source / ("introduction.md" if name == "README.md" else name))
    for document in source.rglob("*.md"):
        relative = document.relative_to(source)
        original = ROOT / relative
        if relative == Path("SUMMARY.md"):
            original = ROOT / "book/src/SUMMARY.md"
        elif relative == Path("introduction.md"):
            original = ROOT / "README.md"

        def repository_link(match):
            target = match.group(1)
            path, _, fragment = target.partition("#")
            if not path or re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", path):
                return match.group(0)
            repository_target = (original.parent / path).resolve()
            if repository_target == ROOT / "README.md":
                destination = Path(os.path.relpath(source / "introduction.md", document.parent)).as_posix()
                suffix = "#" + fragment if fragment else ""
                return f"]({destination}{suffix})"
            if (document.parent / path).exists():
                return match.group(0)
            if repository_target.exists() and repository_target.is_relative_to(ROOT):
                kind = "tree" if repository_target.is_dir() else "blob"
                suffix = "#" + fragment if fragment else ""
                return f"](https://github.com/rustnew/Lift/{kind}/main/{repository_target.relative_to(ROOT)}{suffix})"
            raise ValueError(f"Missing documentation target: {relative}: {target}")

        document.write_text(re.sub(r"]\(([^\s)]+)\)", repository_link, document.read_text()))
    print(f"Book sources and local file links validated: {STAGE}")
    return STAGE


def finalize():
    # mdBook includes the staging source directory in {path}; these paths
    # must refer to the repository sources, including the renamed introduction.
    for page in (STAGE / "book").rglob("*.html"):
        text = page.read_text()
        text = text.replace(EDIT_URL + "src/introduction.md", EDIT_URL + "README.md")
        text = text.replace(EDIT_URL + "src/index.md", EDIT_URL + "README.md")
        page.write_text(text.replace(EDIT_URL + "src/", EDIT_URL))
    check_rendered()


def build_site():
    """Add the English landing and preserve previously shared chapter URLs."""
    site = ROOT / "book/site"
    output = STAGE / "book"
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]["version"]
    replacements = {
        "VERSION": version,
        "TENSOR_SOURCE": (site / "examples/tensor.lif").read_text().rstrip(),
        "QUANTUM_SOURCE": (ROOT / "examples/quantum_bell.lif").read_text().rstrip(),
    }
    template = (site / "index.html").read_text()
    rendered = re.sub(r"@@([A-Z_]+)@@", lambda match: html.escape(replacements[match[1]]), template)
    for name in ("site.css", "site.js"):
        fingerprint = hashlib.sha256((site / name).read_bytes()).hexdigest()[:12]
        rendered = rendered.replace(f"assets/{name}", f"assets/{name}?v={fingerprint}")
    (output / "index.html").write_text(rendered)
    for name in ("site.css", "site.js"):
        shutil.copy2(site / name, assets / name)
    # Older search results and shared links used chapter URLs at the site root.
    # Retired French URLs also lead to English content rather than returning 404.
    redirects = {
        "fr.html": "index.html",
        "docs/POURQUOI-LIFT.html": "WHY-LIFT.html",
        "POURQUOI-LIFT.html": "docs/WHY-LIFT.html",
    }
    for chapter in (output / "docs").glob("*.html"):
        if chapter.name not in ("index.html", "introduction.html", "404.html", "print.html", "fr.html", "POURQUOI-LIFT.html"):
            redirects[chapter.name] = f"docs/{chapter.name}"
    for name, destination in redirects.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        link = html.escape(destination, quote=True)
        target.write_text(
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<meta name="robots" content="noindex">'
            '<title>LIFT — Continue to the English documentation</title>'
            f'<meta http-equiv="refresh" content="0;url={link}"></head>'
            '<body><p>The LIFT website is available in English. '
            f'<a href="{link}">Continue to the current page.</a></p></body></html>'
        )
    print(f"English landing built for LIFT {version}; {len(redirects)} compatibility redirects")


def check_rendered():
    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.targets = []
            self.ids = set()

        def handle_starttag(self, tag, attrs):
            attributes = dict(attrs)
            if "id" in attributes:
                self.ids.add(attributes["id"])
            for key in ("href", "src"):
                if key in attributes:
                    self.targets.append(attributes[key])

    output = STAGE / "book"
    pages = {}
    for page in output.rglob("*.html"):
        parsed = Links()
        parsed.feed(page.read_text())
        pages[page.resolve()] = parsed
    if not pages:
        raise ValueError("No rendered book found; run mdbook build first")
    errors = []
    for page, links in pages.items():
        for raw in links.targets:
            if raw.startswith(EDIT_URL):
                source = ROOT / unquote(urlsplit(raw).path.split("/edit/main/", 1)[1])
                if not source.is_file():
                    errors.append(f"{page.name}: missing edit source {raw}")
            url = urlsplit(raw)
            if url.scheme or url.netloc:
                continue
            if url.path.startswith("/Lift/"):
                target = (output / unquote(url.path[len("/Lift/"):])).resolve()
            else:
                target = (page.parent / unquote(url.path)).resolve() if url.path else page
            if target.is_dir():
                target = target / "index.html"
            if not target.exists():
                errors.append(f"{page.name}: missing file {raw}")
            elif url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids:
                errors.append(f"{page.name}: missing anchor {raw}")
    if errors:
        raise ValueError("\n".join(sorted(set(errors))))
    print(f"Rendered local files and anchors validated across {len(pages)} HTML pages")


def check_live(base_url, attempts=6, pause=10):
    """Compare the public site with this deployment's generated files."""
    check_rendered()
    if urlsplit(base_url).scheme not in ("https", "http") or not urlsplit(base_url).netloc:
        raise ValueError("Expected an HTTP(S) Pages URL")
    base_url = base_url.rstrip("/") + "/"
    output = STAGE / "book"
    pending = {
        path.relative_to(output).as_posix(): path
        for path in output.rglob("*")
        if path.is_file() and not path.name.startswith(".") and path.name != "404.html"
    }
    pending[""] = output / "index.html"  # Also check the normal site entry point.
    total = len(pending)

    def fetch(item):
        relative, path = item
        request = urllib.request.Request(
            base_url + quote(relative),
            headers={"User-Agent": "LIFT-Pages-check", "Cache-Control": "no-cache"},
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                if response.read() != path.read_bytes():
                    return relative, "content differs from the deployed build"
        except OSError as error:
            return relative, str(error)
        return relative, None

    for attempt in range(attempts):
        with ThreadPoolExecutor(max_workers=8) as pool:
            errors = {path: error for path, error in pool.map(fetch, pending.items()) if error}
        if not errors:
            print(f"Live Pages verified: {total} URLs match the deployed build at {base_url}")
            return
        pending = {path: pending[path] for path in errors}
        if attempt + 1 < attempts:
            print(f"Waiting for Pages propagation: {len(errors)} URLs pending", flush=True)
            time.sleep(pause)
    raise ValueError("Live Pages verification failed:\n" + "\n".join(
        f"{base_url}{path}: {error}" for path, error in sorted(errors.items())
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check-rendered", action="store_true")
    action.add_argument("--finalize", action="store_true")
    action.add_argument("--site", action="store_true")
    action.add_argument("--check-live", metavar="URL")
    args = parser.parse_args()
    if args.check_rendered:
        check_rendered()
    elif args.finalize:
        finalize()
    elif args.site:
        build_site()
        check_rendered()
    elif args.check_live:
        check_live(args.check_live)
    else:
        prepare()
