"""
check_setup.py - one command that tells you whether your setup is complete.

It uses only Python's built-in modules, so it works even before the requirements are installed.
It checks: the Python version, the virtual environment, the installed libraries, that every project
file is present and is the delivered version (not an older copy), your PDFs and their parsed output,
your .env file, and finally runs the whole test suite.

Usage (from the project root):
    python scripts/check_setup.py
    python scripts/check_setup.py --no-tests        # skip running the tests
Exit code 0 = nothing failed (warnings are fine); 1 = at least one FAIL.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

OK, WARN, FAIL = "OK", "WARN", "FAIL"
MIN_PYTHON = (3, 10)

# (distribution name, when it is first needed)
LIBRARIES = [
    ("pymupdf", "now"), ("numpy", "now"), ("pytest", "now"),
    ("fastembed", "later"), ("anthropic", "later"), ("python-dotenv", "later"), ("streamlit", "later"),
]
REQUIRED_PDFS = [f"HDFCBANK_FY{year}_annual_report.pdf" for year in range(2023, 2027)]
EXTRA_REQUIRED_FILES = ["eval/golden.jsonl"]            # needed to run; you edit it, so it is not fingerprinted
OPTIONAL_FILES = {                                       # missing is only a warning
    ".gitignore": "keeps your .env and data out of git",
    ".env.example": "a template for .env; not needed to run",
}
PAGE_FIELDS = {"doc_id", "pdf_page", "text", "headings", "removed_lines", "printed_page", "low_text"}
MANIFEST = Path("scripts/manifest.json")


@dataclass
class Check:
    status: str
    name: str
    detail: str = ""
    fix: str = ""


def file_hash(path: Path) -> str:
    """SHA-256 of a file with Windows line endings treated as Unix ones, so copies compare equal."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# --------------------------------------------------------------------------- #
# Individual checks
# --------------------------------------------------------------------------- #
def check_python(version: tuple = tuple(sys.version_info[:3])) -> Check:
    shown = ".".join(str(p) for p in version)
    if tuple(version[:2]) >= MIN_PYTHON:
        return Check(OK, "Python version", shown)
    return Check(FAIL, "Python version", f"{shown} is too old; this project needs "
                 f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer", "Create the virtual environment with a newer Python.")


def check_virtualenv(prefix: str = sys.prefix, base_prefix: str = sys.base_prefix) -> Check:
    if prefix != base_prefix:
        return Check(OK, "Virtual environment", "active")
    return Check(WARN, "Virtual environment", "not active (installing here changes your main Python)",
                 r"Activate it first:  .\.venv\Scripts\Activate.ps1")


def check_libraries(get_version=metadata.version) -> list[Check]:
    checks = []
    for name, needed in LIBRARIES:
        try:
            checks.append(Check(OK, f"Library {name}", get_version(name)))
        except metadata.PackageNotFoundError:
            status = FAIL if needed == "now" else WARN
            detail = "not installed" + ("" if needed == "now" else " (needed from a later step)")
            checks.append(Check(status, f"Library {name}", detail, "pip install -r requirements.txt"))
    return checks


def load_manifest(root: Path) -> dict | None:
    path = root / MANIFEST
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def check_files(root: Path, manifest: dict | None) -> list[Check]:
    if manifest is None:
        return [Check(FAIL, "Project files", f"{MANIFEST} not found", "Copy the whole scripts folder from the zip.")]
    missing = [rel for rel in [*manifest["files"], *EXTRA_REQUIRED_FILES] if not (root / rel).exists()]
    differing = [rel for rel, digest in manifest["files"].items()
                 if (root / rel).exists() and file_hash(root / rel) != digest]
    checks = []
    if missing:
        checks.append(Check(FAIL, "Project files", "missing: " + ", ".join(sorted(missing)),
                            "Copy these from the zip into the same folders."))
    else:
        checks.append(Check(OK, "Project files", f"all {len(manifest['files']) + len(EXTRA_REQUIRED_FILES)} present"))
    if differing:
        checks.append(Check(WARN, "File versions", "differ from the delivered version (an older copy, or edited by you): "
                            + ", ".join(sorted(differing)), "If you did not edit them, copy the new versions over."))
    else:
        checks.append(Check(OK, "File versions", "all present files match the delivered version"))
    optional_missing = [rel for rel in OPTIONAL_FILES if not (root / rel).exists()]
    if optional_missing:
        checks.append(Check(WARN, "Optional files", "missing: " + ", ".join(f"{rel} ({OPTIONAL_FILES[rel]})" for rel in optional_missing),
                            "Safe to ignore, or copy them from the zip."))
    if (root / "src/chunk.py").exists():
        checks.append(Check(WARN, "Old file", "src/chunk.py is left over from an earlier version",
                            "Delete it; the file is now called chunker.py."))
    return checks


def check_data(root: Path) -> list[Check]:
    raw = root / "data/raw"
    present = [name for name in REQUIRED_PDFS if (raw / name).exists()]
    absent = [name for name in REQUIRED_PDFS if name not in present]
    checks = []
    if absent:
        checks.append(Check(WARN, "PDFs in data/raw", f"{len(present)} of {len(REQUIRED_PDFS)} found; missing: "
                            + ", ".join(absent), "Save the reports with exactly these names."))
    else:
        checks.append(Check(OK, "PDFs in data/raw", f"all {len(REQUIRED_PDFS)} found"))

    not_parsed, old_format = [], []
    for name in present:
        doc_id = name[:-4]
        pages = root / "data/processed" / f"{doc_id}.pages.jsonl"
        if not pages.exists():
            not_parsed.append(doc_id)
            continue
        with open(pages, encoding="utf-8") as f:
            first = json.loads(f.readline() or "{}")
        if not PAGE_FIELDS <= set(first):
            old_format.append(doc_id)
    if not_parsed:
        checks.append(Check(WARN, "Parsed pages", "not parsed yet: " + ", ".join(not_parsed),
                            "python src/parse.py parse data/raw"))
    elif old_format:
        checks.append(Check(WARN, "Parsed pages", "made by an older parse.py: " + ", ".join(old_format),
                            "python src/parse.py parse data/raw --force"))
    elif present:
        checks.append(Check(OK, "Parsed pages", f"{len(present)} documents parsed with the current format"))
    return checks


def check_env(root: Path) -> Check:
    path = root / ".env"
    if not path.exists():
        return Check(WARN, ".env file", "not created yet (needed from Step 8)", "Copy .env.example to .env")
    match = re.search(r"^[ \t]*ANTHROPIC_API_KEY[ \t]*=[ \t]*([^\r\n#]*)", path.read_text(encoding="utf-8"), re.MULTILINE)
    value = match.group(1).strip().strip("'\"") if match else ""
    if not value:
        return Check(WARN, ".env file", "exists, but ANTHROPIC_API_KEY is empty (needed from Step 8)",
                     "Paste your key after the equals sign.")
    return Check(OK, ".env file", "exists and ANTHROPIC_API_KEY is set (value not shown)")


def default_test_runner(root: Path) -> tuple[int, str]:
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                          cwd=root, capture_output=True, text=True, timeout=600)
    return proc.returncode, proc.stdout + proc.stderr


def check_tests(root: Path, manifest: dict | None, runner=default_test_runner, pytest_installed: bool = True) -> Check:
    if not pytest_installed:
        return Check(WARN, "Test suite", "skipped because pytest is not installed", "pip install -r requirements.txt")
    code, output = runner(root)
    summary = output.strip().splitlines()[-1] if output.strip() else "no output"
    passed = re.search(r"(\d+) passed", output)
    failed = re.search(r"(\d+) failed", output)
    if code != 0 or failed or not passed:
        return Check(FAIL, "Test suite", summary, "Send me the full output of: pytest -q")
    expected = (manifest or {}).get("expected_tests")
    if expected and int(passed.group(1)) != expected:
        return Check(WARN, "Test suite", f"{passed.group(1)} passed, but {expected} were expected: "
                     "some test files may be missing or old")
    return Check(OK, "Test suite", summary)


# --------------------------------------------------------------------------- #
# Run everything
# --------------------------------------------------------------------------- #
def run_checks(root: Path, run_tests: bool = True, test_runner=default_test_runner) -> list[Check]:
    manifest = load_manifest(root)
    libraries = check_libraries()
    checks = [check_python(), check_virtualenv(), *libraries, *check_files(root, manifest), *check_data(root), check_env(root)]
    pytest_ok = next(c.status for c in libraries if c.name == "Library pytest") == OK
    if run_tests:
        checks.append(check_tests(root, manifest, test_runner, pytest_installed=pytest_ok))
    return checks


def format_report(checks: list[Check]) -> str:
    lines = []
    for c in checks:
        lines.append(f"[{c.status:<4}] {c.name}" + (f": {c.detail}" if c.detail else ""))
        if c.status != OK and c.fix:
            lines.append(f"         -> {c.fix}")
    counts = {s: sum(1 for c in checks if c.status == s) for s in (OK, WARN, FAIL)}
    lines.append(f"\n{counts[OK]} ok, {counts[WARN]} warning(s), {counts[FAIL]} failure(s).")
    lines.append("Setup is complete: nothing failed." if not counts[FAIL]
                 else "Setup is NOT complete: fix the FAIL lines above and run this again.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that the project is set up correctly")
    parser.add_argument("--root", default=".", help="project folder (default: the current folder)")
    parser.add_argument("--no-tests", action="store_true", help="skip running the test suite")
    args = parser.parse_args(argv)
    checks = run_checks(Path(args.root).resolve(), run_tests=not args.no_tests)
    print(format_report(checks))
    return 1 if any(c.status == FAIL for c in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
