"""Book regressions: repository edit links and the actual deployed files."""
import io
import html
from pathlib import Path
import tempfile
import sys
import unittest
import urllib.error
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_book as book


class Book(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.stage = self.root / "staging"
        self.output = self.stage / "book"
        self.output.mkdir(parents=True)
        (self.root / "README.md").write_text("# LIFT")
        (self.output / "index.html").write_text('<h1 id="lift">LIFT</h1><link href="style.css">')
        (self.output / "style.css").write_text("body { color: black; }")
        (self.output / ".nojekyll").write_text("")
        self.patch = patch.multiple(book, ROOT=self.root, STAGE=self.stage)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def response(self, request, **kwargs):
        relative = request.full_url.removeprefix("https://example.test/Lift/") or "index.html"
        return io.BytesIO((self.output / relative).read_bytes())

    def test_edit_links_refer_to_repository_sources(self):
        index = self.output / "index.html"
        index.write_text(f'<a href="{book.EDIT_URL}src/index.md">Edit</a>')
        with self.assertRaisesRegex(ValueError, "missing edit source"):
            book.check_rendered()
        book.finalize()
        self.assertIn(book.EDIT_URL + "README.md", index.read_text())
        (self.root / "docs").mkdir()
        (self.root / "docs/guide.md").write_text("Guide")
        (self.output / "guide.html").write_text(f'<a href="{book.EDIT_URL}src/docs/guide.md">Edit</a>')
        book.finalize()
        self.assertIn(book.EDIT_URL + "docs/guide.md", (self.output / "guide.html").read_text())

    def test_landing_keeps_the_book_and_escapes_real_example_sources(self):
        site = self.root / "book/site"
        (site / "examples").mkdir(parents=True)
        (self.root / "examples").mkdir()
        (self.root / "Cargo.toml").write_text('[workspace.package]\nversion="0.5.0"\n')
        source = '%y = "tensor.relu"(%x) : tensor<4xf32>'
        (site / "examples/tensor.lif").write_text(source)
        (self.root / "examples/quantum_bell.lif").write_text('"quantum.h"(%q)')
        (site / "index.html").write_text('<link href="assets/site.css"><script src="assets/site.js"></script><h1>LIFT @@VERSION@@</h1><pre>@@TENSOR_SOURCE@@</pre>@@QUANTUM_SOURCE@@')
        for name in ("site.css", "site.js"):
            (site / name).write_text("asset")
        (self.output / "introduction.html").write_text("Original book introduction")
        (self.output / "fr.html").write_text("Obsolete French page")
        (self.output / "docs").mkdir()
        (self.output / "docs/LIFT_Guide.html").write_text("Current guide")
        (self.output / "LIFT_Guide.html").write_text("Obsolete root guide")
        book.build_site()
        rendered = (self.output / "index.html").read_text()
        self.assertIn("LIFT 0.5.0", rendered)
        self.assertIn(html.escape(source), rendered)
        self.assertNotIn("@@", rendered)
        self.assertIn("assets/site.css?v=", rendered)
        self.assertIn("assets/site.js?v=", rendered)
        retired = (self.output / "fr.html").read_text()
        self.assertIn('lang="en"', retired)
        self.assertIn('content="0;url=index.html"', retired)
        self.assertNotIn("Obsolete French", retired)
        self.assertIn('url=docs/LIFT_Guide.html', (self.output / "LIFT_Guide.html").read_text())
        self.assertIn('url=WHY-LIFT.html', (self.output / "docs/POURQUOI-LIFT.html").read_text())
        self.assertEqual((self.output / "docs/LIFT_Guide.html").read_text(), "Current guide")
        self.assertEqual((self.output / "introduction.html").read_text(), "Original book introduction")
        self.assertEqual((self.output / "assets/site.js").read_text(), "asset")
        (site / "site.css").write_text("updated asset")
        book.build_site()
        self.assertNotEqual((self.output / "index.html").read_text(), rendered)

    def test_book_readme_links_target_the_preserved_introduction(self):
        (self.root / "book/src").mkdir(parents=True)
        (self.root / "book/book.toml").write_text('[book]\ntitle="LIFT"\n')
        (self.root / "book/src/SUMMARY.md").write_text('- [Introduction](README.md)\n')
        (self.root / "docs").mkdir()
        (self.root / "docs/guide.md").write_text('[Start](../README.md#quick-start)')
        for name in ("CHANGELOG.md", "CONTRIBUTING.md", "LICENSE", "CODE_OF_CONDUCT.md", "SECURITY.md"):
            (self.root / name).write_text(name)
        book.prepare()
        self.assertIn("(introduction.md)", (self.stage / "src/SUMMARY.md").read_text())
        self.assertIn("(../introduction.md#quick-start)", (self.stage / "src/docs/guide.md").read_text())
        self.assertEqual((self.stage / "src/introduction.md").read_text(), (self.root / "README.md").read_text())

    def test_live_home_page_and_assets_must_match_the_build(self):
        with patch.object(book.urllib.request, "urlopen", side_effect=self.response) as fetch:
            book.check_live("https://example.test/Lift/", attempts=1)
        urls = {call.args[0].full_url for call in fetch.call_args_list}
        self.assertEqual(urls, {"https://example.test/Lift/", "https://example.test/Lift/index.html", "https://example.test/Lift/style.css"})

    def test_stale_public_content_fails(self):
        with patch.object(book.urllib.request, "urlopen", side_effect=lambda *a, **k: io.BytesIO(b"old build")):
            with self.assertRaisesRegex(ValueError, "content differs"):
                book.check_live("https://example.test/Lift/", attempts=1)

    def test_missing_public_asset_fails(self):
        def response(request, **kwargs):
            if request.full_url.endswith("style.css"):
                raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)
            return self.response(request, **kwargs)
        with patch.object(book.urllib.request, "urlopen", side_effect=response):
            with self.assertRaisesRegex(ValueError, "style.css.*404"):
                book.check_live("https://example.test/Lift/", attempts=1)

    def test_propagating_content_is_retried(self):
        stale = True
        def response(request, **kwargs):
            nonlocal stale
            if request.full_url.endswith("style.css") and stale:
                stale = False
                return io.BytesIO(b"previous CSS")
            return self.response(request, **kwargs)
        with patch.object(book.urllib.request, "urlopen", side_effect=response), patch.object(book.time, "sleep") as sleep:
            book.check_live("https://example.test/Lift/", attempts=2, pause=1)
            sleep.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
