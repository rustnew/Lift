#!/usr/bin/env python3
"""Stage the book with repository-relative documentation paths and check links."""
from pathlib import Path
from html.parser import HTMLParser
import os
import re
import shutil
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "target/book-staging"


def prepare():
    STAGE.mkdir(parents=True, exist_ok=True)
    source = STAGE / "src"
    if source.exists():
        shutil.rmtree(source)  # generated staging tree, never repository sources
    source.mkdir()
    shutil.copy2(ROOT / "book/book.toml", STAGE / "book.toml")
    summary = (ROOT / "book/src/SUMMARY.md").read_text()
    (source / "SUMMARY.md").write_text(summary.replace("(README.md)", "(index.md)"))
    shutil.copytree(ROOT / "docs", source / "docs")
    for name in ["README.md", "CHANGELOG.md", "CONTRIBUTING.md", "LICENSE", "CODE_OF_CONDUCT.md", "SECURITY.md"]:
        shutil.copy2(ROOT / name, source / ("index.md" if name == "README.md" else name))
    for document in source.rglob("*.md"):
        relative = document.relative_to(source)
        original = ROOT / relative
        if relative == Path("SUMMARY.md"):
            original = ROOT / "book/src/SUMMARY.md"
        elif relative == Path("index.md"):
            original = ROOT / "README.md"

        def repository_link(match):
            target = match.group(1)
            path, _, fragment = target.partition("#")
            if not path or re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", path):
                return match.group(0)
            repository_target = (original.parent / path).resolve()
            if repository_target == ROOT / "README.md":
                destination = Path(os.path.relpath(source / "index.md", document.parent)).as_posix()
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


if __name__ == "__main__":
    if "--check-rendered" in sys.argv:
        check_rendered()
    else:
        prepare()
