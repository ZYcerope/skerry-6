from __future__ import annotations

import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.buildcpp import build_cpp


class build_py(_build_py):
    def run(self) -> None:
        try:
            build_cpp(ROOT / "src" / "skerry6", quiet=True)
        except Exception as exc:
            sys.stderr.write(f"C++ engine build skipped: {type(exc).__name__}\n")
        super().run()


setup(cmdclass={"build_py": build_py})
