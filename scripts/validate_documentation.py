#!/usr/bin/env python3
"""Verify complete documentation IR/configs and run selected exact Rust examples."""
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LIFT = Path(os.environ.get("LIFT_BIN", ROOT / "target/debug/lift")).resolve()


def blocks(document):
    lines = document.read_text().splitlines()
    start = None
    for index, line in enumerate(lines, 1):
        if not line.startswith("```"):
            continue
        if start is None:
            start, language = index, line[3:].strip()
        else:
            yield start, language, "\n".join(lines[start:index-1]) + "\n"
            start = None


def run(args, cwd):
    result = subprocess.run([str(a) for a in args], cwd=cwd, capture_output=True, text=True, timeout=180)
    if result.returncode:
        raise RuntimeError(f"Command failed: {args}\n{result.stdout}\n{result.stderr}")


def main():
    totals = {"complete_ir": 0, "configurations": 0, "cli_commands": 0, "rust_examples": 0}
    with tempfile.TemporaryDirectory(prefix="lift-docs-") as directory:
        scratch = Path(directory)
        for document in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
            outputs = {}
            for line, language, source in blocks(document):
                label = f"{document.stem}-{line}"
                complete = language in ("", "lif", "lift") and "module @" in source and "func @" in source and source.lstrip().startswith(("module @", "#dialect"))
                if complete and not any(token in source for token in ("...", "…", "←", "type0")):
                    fixture = scratch / f"{label}.lif"
                    fixture.write_text(source)
                    run([LIFT, "verify", fixture], ROOT)
                    totals["complete_ir"] += 1
                elif language in ("ini", "lith", "toml") and "[optimisation]" in source and "[dependencies]" not in source and "..." not in source:
                    fixture = scratch / f"{label}.lith"
                    fixture.write_text(source)
                    model = "quantum_bell" if "[quantum]" in source else "tensor_mlp"
                    run([LIFT, "optimise", ROOT / f"examples/{model}.lif", "--config", fixture], ROOT)
                    totals["configurations"] += 1
                elif language in ("bash", "sh", "shell"):
                    for number, command in enumerate(source.splitlines()):
                        cargo_cli = command.startswith("cargo run ") and "-p lift-cli -- " in command
                        if not (command.startswith("lift ") or cargo_cli) or any(c in command for c in ("|", ">", ";", "$", "\\")):
                            continue
                        args = shlex.split(command)
                        if cargo_cli:
                            args = ["lift", *args[args.index("--")+1:]]
                        args = [outputs.get(arg, arg) for arg in args]
                        inputs = [arg for arg in args if arg.endswith(".lif")]
                        if not inputs or not (ROOT / inputs[0]).is_file():
                            continue
                        if "--config" in args and not (ROOT / args[args.index("--config")+1]).is_file():
                            continue
                        for flag in ("-o", "--output"):
                            if flag in args:
                                index = args.index(flag)+1
                                original = args[index]
                                args[index] = str(scratch / f"{label}-{number}-{Path(original).name}")
                                outputs[original] = args[index]
                        args[0] = str(LIFT)
                        run(args, ROOT)
                        totals["cli_commands"] += 1

        manifest = scratch / "Cargo.toml"
        dependencies = "\n".join(f'{name} = {{ path = {json.dumps(str(ROOT / "crates" / name))} }}' for name in ["lift-core", "lift-ast", "lift-tensor", "lift-opt", "lift-export"])
        manifest.write_text('[package]\nname="lift-documentation-check"\nversion="0.0.0"\nedition="2021"\n[dependencies]\n' + dependencies + "\n")
        binaries = scratch / "src/bin"
        binaries.mkdir(parents=True)
        readme = next(body for _, language, body in blocks(ROOT / "README.md") if language == "rust")
        (binaries / "readme.rs").write_text(readme)
        for name, file, section, following in [
            ("manual_shape", "LIFT_Manual.md", "### 5.6", "### 5.7"),
            ("guide_shape", "LIFT_Guide.md", "### 4.2", "### 4.3"),
            ("manual_quantization", "LIFT_Manual.md", "### 11.4", "### 11.5"),
        ]:
            text = (ROOT / "docs" / file).read_text().split(section, 1)[1].split(following, 1)[0]
            rust = re.search(r"```rust\n(.*?)```", text, re.S).group(1)
            setup = "let mut ctx = lift_core::Context::new();\n" if name == "manual_quantization" else ""
            (binaries / f"{name}.rs").write_text("fn main() {\n" + setup + rust + "\n}\n")
        for binary in sorted(binaries.glob("*.rs")):
            run(["cargo", "run", "--offline", "--quiet", "--manifest-path", manifest, "--bin", binary.stem], scratch)
            totals["rust_examples"] += 1
    print(json.dumps(totals, indent=2))
    print("Documentation checks passed. Fragments and planned/illustrative APIs are not execution qualification.")


if __name__ == "__main__":
    main()
