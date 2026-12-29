from __future__ import annotations

import sys
from pathlib import Path

ALLOWED_SPECIAL = {
    "CITATION.cff",
    "CODE_OF_CONDUCT.md",
    "SECURITY.md",
    "NOTICE",
    "LICENSE",
    "README.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "pyproject.toml",
    "uv.lock",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    ".gitignore",
    ".editorconfig",
    ".pre-commit-config.yaml",
    "ci.yml",
    "security.yml",
    "release.yml",
    "docs.yml",
    "bugreport.md",
    "featureproposal.md",
}
IGNORED_DIRS = {".git", ".venv", "target", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules", "dist", "build", ".egg-info"}
FORBIDDEN_NAME_TOKENS = (".svg", "package.json", "vite.config", "next.config")


def iterate_repo_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if any(part in IGNORED_DIRS or part.endswith(".egg-info") for part in path.parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def check(root: Path) -> list[str]:
    problems: list[str] = []
    for path in iterate_repo_files(root):
        relative = path.relative_to(root)
        name = path.name
        if name in ALLOWED_SPECIAL or name.startswith("."):
            if "-" in name and name not in ALLOWED_SPECIAL:
                problems.append(f"hyphenated dotfile: {relative}")
            continue
        if "-" in name:
            problems.append(f"hyphenated file name: {relative}")
        for parent in relative.parts[:-1]:
            if "-" in parent and parent not in {"skerry-6", ".github"}:
                problems.append(f"hyphenated directory name: {relative}")
                break
        lowered = relative.as_posix().lower()
        for token in FORBIDDEN_NAME_TOKENS:
            if token in lowered:
                problems.append(f"forbidden asset or frontend file: {relative}")
    return sorted(set(problems))


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    problems = check(root)
    if problems:
        for problem in problems:
            sys.stderr.write(problem + "\n")
        return 1
    print("repository tree policy satisfied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
