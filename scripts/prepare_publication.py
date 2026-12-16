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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default=os.environ.get("GITHUB_REF", ""))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--ensure-tag", action="store_true")
    action.add_argument("--exists", choices=ORDER)
    action.add_argument("--verify", action="store_true")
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
    else:
        crates = missing_crates(version)
        print(f"Release {version}: {len(crates)} crates still need publication")
        output = os.environ.get("GITHUB_OUTPUT")
        if output:
            with open(output, "a") as destination:
                destination.write(f"version={version}\ncrates={' '.join(crates)}\n")


if __name__ == "__main__":
    main()
