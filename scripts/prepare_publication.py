#!/usr/bin/env python3
"""Plan a versioned crates.io release, preserve its tag, and verify uploads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.error
import urllib.request
from urllib.parse import quote

from validate_release import ORDER, ROOT


def registry_entry(name, version):
    request = urllib.request.Request(
        f"https://index.crates.io/{name[:2]}/{name[2:4]}/{name}",
        headers={"User-Agent": "LIFT-publication", "Cache-Control": "no-cache"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            rows = response.read().decode().splitlines()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise
    for row in rows:
        entry = json.loads(row)
        if entry["vers"] == version:
            if entry["yanked"]:
                raise ValueError(f"{name} {version} is yanked; select a new release version")
            return entry
    return None


def validate_ref(ref, version):
    if ref != "refs/heads/main" and ref != f"refs/tags/v{version}":
        raise ValueError(f"Release requires main or refs/tags/v{version}; got {ref}")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def ensure_tag(version):
    ref = f"refs/tags/v{version}"
    result = subprocess.run(
        ["git", "ls-remote", "--exit-code", "--tags", "origin", ref, ref + "^{}"],
        cwd=ROOT, capture_output=True, text=True,
    )
    head = git("rev-parse", "HEAD")
    if result.returncode == 0:
        references = dict(line.split()[::-1] for line in result.stdout.splitlines())
        target = references.get(ref + "^{}", references.get(ref))
        if target != head:
            raise ValueError(f"{ref} points to {target}, current source is {head}; refusing to move it")
        print(f"Existing {ref} matches the release source")
    elif result.returncode == 2:
        git("tag", f"v{version}", head)
        subprocess.run(["git", "push", "origin", ref], cwd=ROOT, check=True)
    else:
        raise RuntimeError(f"Cannot inspect release tag: {result.stderr}")


def missing_crates(version):
    return [name for name in ORDER if registry_entry(name, version) is None]


def verify_publication(version, target_directory):
    for name in ORDER:
        entry = registry_entry(name, version)
        if entry is None:
            raise ValueError(f"Publication incomplete: {name} {version} is absent")
        archive = Path(target_directory) / "package" / f"{name}-{version}.crate"
        if archive.exists() and hashlib.sha256(archive.read_bytes()).hexdigest() != entry["cksum"]:
            raise ValueError(f"Published checksum differs from the built archive: {name}")
    print(f"All {len(ORDER)} crates at {version} confirmed in the registry")


def github_api(path, payload=None):
    request = urllib.request.Request(
        f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/{path}",
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "LIFT-publication",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def publish_github_release(version, target_directory):
    # Also run when every crate already exists: a successful upload alone does
    # not update GitHub's latest release or the README release badge.
    verify_publication(version, target_directory)
    tag = f"v{version}"
    github_api(f"git/ref/tags/{quote(tag, safe='')}")  # Never invent or move a tag.
    try:
        release = github_api(f"releases/tags/{quote(tag, safe='')}")
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        repository = os.environ["GITHUB_REPOSITORY"]
        source = f"https://github.com/{repository}/blob/{tag}"
        release = github_api("releases", {
            "tag_name": tag,
            "name": tag,
            "draft": False,
            "prerelease": False,
            "make_latest": "true",
            "body": (
                f"All {len(ORDER)} LIFT crates at {version} are published on "
                "[crates.io](https://crates.io/crates/lift-core).\n\n"
                f"```bash\ncargo install lift-cli --version {version} --locked\n```\n\n"
                f"See [CHANGELOG.md]({source}/CHANGELOG.md) for changes and migration notes.\n\n"
                "LIFT remains experimental. See the "
                f"[supported execution boundaries]({source}/docs/PRODUCTION-SUBSET.md)."
            ),
        })
    if release["draft"] or release["prerelease"]:
        raise ValueError(f"{tag} exists as a draft or prerelease; expected a published release")
    print(f"GitHub Release confirmed: {release['html_url']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default=os.environ.get("GITHUB_REF", ""))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--ensure-tag", action="store_true")
    action.add_argument("--exists", choices=ORDER)
    action.add_argument("--verify", action="store_true")
    action.add_argument("--github-release", action="store_true")
    args = parser.parse_args()
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
        cwd=ROOT, text=True,
    ))
    version = next(p["version"] for p in metadata["packages"] if p["name"] == "lift-core")
    validate_ref(args.ref, version)
    if args.ensure_tag:
        ensure_tag(version)
    elif args.exists:
        if registry_entry(args.exists, version) is None:
            raise SystemExit(3)
    elif args.verify:
        verify_publication(version, metadata["target_directory"])
    elif args.github_release:
        publish_github_release(version, metadata["target_directory"])
    else:
        crates = missing_crates(version)
        print(f"Release {version}: {len(crates)} crates still need publication")
        output = os.environ.get("GITHUB_OUTPUT")
        if output:
            with open(output, "a") as destination:
                destination.write(f"version={version}\ncrates={' '.join(crates)}\n")


if __name__ == "__main__":
    main()
