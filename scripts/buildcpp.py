from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def output_name() -> str:
    if sys.platform == "win32":
        return "_nativecpp.dll"
    if sys.platform == "darwin":
        return "_nativecpp.dylib"
    return "_nativecpp.so"


def build_cpp(dest: Path | None = None, *, quiet: bool = False) -> Path | None:
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        if not quiet:
            sys.stderr.write("C++ compiler not found; CPU fallback remains available\n")
        return None
    target_dir = dest if dest is not None else ROOT / "src" / "skerry6"
    target_dir.mkdir(parents=True, exist_ok=True)
    output = target_dir / output_name()
    sources = [
        ROOT / "native" / "cpp" / "src" / "boxindex.cpp",
        ROOT / "native" / "cpp" / "src" / "imageops.cpp",
        ROOT / "native" / "cpp" / "src" / "nativecpp.cpp",
    ]
    command = [
        compiler,
        "-std=c++23",
        "-O3",
        "-shared",
        "-fPIC",
        f"-I{ROOT / 'native' / 'cpp' / 'include'}",
        "-o",
        str(output),
        *[str(source) for source in sources],
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        if not quiet:
            sys.stderr.write(completed.stdout)
            sys.stderr.write(completed.stderr)
        return None
    if not quiet:
        print(f"built {output.relative_to(ROOT)}")
    return output


if __name__ == "__main__":
    sys.exit(0 if build_cpp() is not None else 1)
