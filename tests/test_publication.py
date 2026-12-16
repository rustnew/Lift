"""Release guards: exact refs/tags, resumable uploads and archive identity."""
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_publication as release


class Publication(unittest.TestCase):
    def test_registry_lookup_uses_the_exact_version(self):
        body = b'{"vers":"0.4.8","yanked":false,"cksum":"old"}\n{"vers":"0.5.0","yanked":false,"cksum":"new"}\n'
        with patch.object(release.urllib.request, "urlopen", return_value=io.BytesIO(body)):
            self.assertEqual(release.registry_entry("lift-core", "0.5.0")["cksum"], "new")

    def test_registry_authorization_error_is_not_treated_as_absence(self):
        error = urllib.error.HTTPError("https://index.crates.io", 403, "Forbidden", {}, None)
        with patch.object(release.urllib.request, "urlopen", side_effect=error):
            with self.assertRaises(urllib.error.HTTPError):
                release.registry_entry("lift-core", "0.5.0")

    def test_yanked_version_cannot_be_republished(self):
        with patch.object(release.urllib.request, "urlopen", return_value=io.BytesIO(b'{"vers":"0.5.0","yanked":true}\n')):
            with self.assertRaisesRegex(ValueError, "yanked"):
                release.registry_entry("lift-core", "0.5.0")

    def test_only_main_or_exact_version_tag_is_accepted(self):
        release.validate_ref("refs/heads/main", "0.5.0")
        release.validate_ref("refs/tags/v0.5.0", "0.5.0")
        for ref in ("refs/heads/other", "refs/tags/v0.4.8", "main", ""):
            with self.assertRaises(ValueError):
                release.validate_ref(ref, "0.5.0")

    def test_partial_release_resumes_in_dependency_order(self):
        with patch.object(release, "registry_entry", side_effect=lambda name, _: {} if name in release.ORDER[:3] else None):
            self.assertEqual(release.missing_crates("0.5.0"), list(release.ORDER[3:]))

    def test_existing_tag_cannot_be_moved(self):
        result = subprocess.CompletedProcess([], 0, "old refs/tags/v0.5.0\n", "")
        with patch.object(release.subprocess, "run", return_value=result) as run, patch.object(release, "git", return_value="current") as git:
            with self.assertRaisesRegex(ValueError, "refusing to move"):
                release.ensure_tag("0.5.0")
            self.assertEqual(run.call_count, 1)
            git.assert_called_once_with("rev-parse", "HEAD")

    def test_annotated_tag_uses_peeled_commit(self):
        result = subprocess.CompletedProcess([], 0, "tag refs/tags/v0.5.0\ncurrent refs/tags/v0.5.0^{}\n", "")
        with patch.object(release.subprocess, "run", return_value=result) as run, patch.object(release, "git", return_value="current"):
            release.ensure_tag("0.5.0")
            self.assertEqual(run.call_count, 1)

    def test_tag_network_failure_does_not_create_a_tag(self):
        result = subprocess.CompletedProcess([], 128, "", "network unavailable")
        with patch.object(release.subprocess, "run", return_value=result) as run, patch.object(release, "git", return_value="current") as git:
            with self.assertRaisesRegex(RuntimeError, "Cannot inspect"):
                release.ensure_tag("0.5.0")
            self.assertEqual(run.call_count, 1)
            git.assert_called_once_with("rev-parse", "HEAD")

    def test_missing_registry_version_prevents_success(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(release, "registry_entry", return_value=None):
            with self.assertRaisesRegex(ValueError, "Publication incomplete"):
                release.verify_publication("0.5.0", directory)

    def test_uploaded_archive_checksum_is_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "package"
            package.mkdir()
            (package / "lift-core-0.5.0.crate").write_bytes(b"uploaded archive")
            with patch.object(release, "registry_entry", return_value={"cksum": "wrong"}):
                with self.assertRaisesRegex(ValueError, "checksum differs"):
                    release.verify_publication("0.5.0", directory)
            with patch.object(release, "registry_entry", return_value={"cksum": hashlib.sha256(b"uploaded archive").hexdigest()}):
                release.verify_publication("0.5.0", directory)


if __name__ == "__main__":
    unittest.main()
