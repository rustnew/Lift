#!/usr/bin/env python3
"""Check release metadata and the actual archives built by cargo package."""
import argparse
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
ORDER = (
    "lift-core", "lift-config", "lift-ast", "lift-tensor", "lift-quantum",
    "lift-export", "lift-hybrid", "lift-import", "lift-opt", "lift-sim",
    "lift-predict", "lift-codegen", "lift-cli",
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="Require the exact v<workspace version> tag")
    parser.add_argument("--check-archives", action="store_true")
    args = parser.parse_args()
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
        cwd=ROOT, text=True,
    ))
    packages = {p["name"]: p for p in metadata["packages"]}
    published = {name for name, p in packages.items() if p["publish"] != []}
    check(published == set(ORDER), "Published crate set differs from release order")
    version = packages["lift-core"]["version"]
    if args.tag is not None:
        check(args.tag == f"v{version}", f"Expected release tag v{version}, got {args.tag}")
    seen = set()
    for name in ORDER:
        package = packages[name]
        check(package["version"] == version, f"Version mismatch: {name}")
        check(package["rust_version"] == "1.80", f"Unexpected MSRV: {name}")
        for field in ("description", "repository", "readme", "license"):
            check(package.get(field), f"Missing {field}: {name}")
        for dependency in package["dependencies"]:
            if dependency["name"] in packages:
                check(dependency["req"] == f"^{version}",
                      f"Internal version mismatch: {name} -> {dependency['name']}")
                if dependency["kind"] != "dev":
                    check(dependency["name"] in seen,
                          f"Invalid publish order: {name} -> {dependency['name']}")
        if args.check_archives:
            archive = Path(metadata["target_directory"]) / "package" / f"{name}-{version}.crate"
            prefix = f"{name}-{version}/"
            with tarfile.open(archive) as tar:
                for filename in ("LICENSE", "README.md", "Cargo.toml", "Cargo.lock"):
                    check(prefix + filename in tar.getnames(), f"Missing {filename}: {archive}")
                check(tar.extractfile(prefix + "LICENSE").read() == (ROOT / "LICENSE").read_bytes(),
                      f"Incorrect bundled license: {name}")
                if name == "lift-export":
                    filename = "runtime/cpu_runtime.c"
                    check(tar.extractfile(prefix + filename).read() ==
                          (ROOT / "crates/lift-export" / filename).read_bytes(),
                          "LLVM CPU runtime missing or stale in packaged lift-export")
        seen.add(name)
    print(f"Release {version}: {len(ORDER)} crates, metadata and dependency order passed"
          + ("; archive contents passed" if args.check_archives else ""))


if __name__ == "__main__":
    main()
