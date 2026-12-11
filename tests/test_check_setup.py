"""Tests for scripts/check_setup.py. Run with:  pytest -v"""

import importlib.metadata as metadata
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_setup as cs  # noqa: E402

DOC = "HDFCBANK_FY2026_annual_report"
GOOD_PAGE = {"doc_id": DOC, "pdf_page": 1, "text": "x", "headings": [], "removed_lines": [], "printed_page": None, "low_text": False}


def statuses(checks):
    return [c.status for c in checks]


def make_project(tmp_path, files=None, expected_tests=5):
    """A fake project folder with a manifest that matches the files written."""
    files = files or {"src/a.py": "print('a')\n", "tests/test_a.py": "def test_a(): pass\n"}
    digests = {}
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        digests[rel] = cs.file_hash(path)
    for rel in [*cs.EXTRA_REQUIRED_FILES, *cs.OPTIONAL_FILES]:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    (tmp_path / "scripts").mkdir(exist_ok=True)
    manifest = {"expected_tests": expected_tests, "files": digests}
    (tmp_path / "scripts/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


# --- Python and virtual environment ----------------------------------------------------------
def test_python_version_check():
    assert cs.check_python((3, 12, 3)).status == cs.OK
    assert cs.check_python((3, 10, 0)).status == cs.OK
    old = cs.check_python((3, 9, 18))
    assert old.status == cs.FAIL and "too old" in old.detail and "3.10" in old.detail


def test_virtualenv_check():
    assert cs.check_virtualenv("/env", "/usr").status == cs.OK
    inactive = cs.check_virtualenv("/usr", "/usr")
    assert inactive.status == cs.WARN and "Activate" in inactive.fix


# --- libraries -------------------------------------------------------------------------------
def test_libraries_missing_now_fail_and_missing_later_only_warn():
    def versions(name):
        if name in ("pymupdf", "streamlit"):
            raise metadata.PackageNotFoundError(name)
        return "1.2.3"

    by_name = {c.name: c for c in cs.check_libraries(versions)}
    assert by_name["Library pymupdf"].status == cs.FAIL and "not installed" in by_name["Library pymupdf"].detail
    assert by_name["Library streamlit"].status == cs.WARN and "later step" in by_name["Library streamlit"].detail
    assert by_name["Library numpy"].status == cs.OK and by_name["Library numpy"].detail == "1.2.3"
    assert by_name["Library pymupdf"].fix == "pip install -r requirements.txt"


def test_all_libraries_present():
    assert set(statuses(cs.check_libraries(lambda name: "1.0"))) == {cs.OK}


# --- project files -----------------------------------------------------------------------------
def test_files_all_present_and_current(tmp_path):
    manifest = make_project(tmp_path)
    checks = cs.check_files(tmp_path, manifest)
    assert statuses(checks) == [cs.OK, cs.OK] and "all 3 present" in checks[0].detail


def test_missing_file_is_a_failure_and_named(tmp_path):
    manifest = make_project(tmp_path)
    (tmp_path / "src/a.py").unlink()
    first = cs.check_files(tmp_path, manifest)[0]
    assert first.status == cs.FAIL and "src/a.py" in first.detail
    (tmp_path / "eval/golden.jsonl").unlink()
    assert "eval/golden.jsonl" in cs.check_files(tmp_path, manifest)[0].detail


def test_missing_optional_files_only_warn_and_the_rest_still_pass(tmp_path):
    """Regression: a renamed .env.example used to make the whole setup 'NOT complete'."""
    manifest = make_project(tmp_path)
    (tmp_path / ".env.example").unlink()
    checks = cs.check_files(tmp_path, manifest)
    assert statuses(checks) == [cs.OK, cs.OK, cs.WARN]
    assert ".env.example" in checks[2].detail and "not needed to run" in checks[2].detail and "Safe to ignore" in checks[2].fix
    (tmp_path / ".gitignore").unlink()
    assert ".gitignore" in cs.check_files(tmp_path, manifest)[2].detail


def test_optional_files_never_make_the_command_fail(tmp_path, capsys):
    make_project(tmp_path)
    (tmp_path / ".env.example").unlink()
    (tmp_path / ".gitignore").unlink()
    assert cs.main(["--root", str(tmp_path), "--no-tests"]) == 0
    assert "Setup is complete" in capsys.readouterr().out


def test_versions_are_still_reported_when_a_required_file_is_missing(tmp_path):
    manifest = make_project(tmp_path)
    (tmp_path / "src/a.py").unlink()
    checks = cs.check_files(tmp_path, manifest)
    assert checks[0].status == cs.FAIL
    assert [c.name for c in checks].count("File versions") == 1 and checks[1].status == cs.OK


def test_an_older_or_edited_file_is_a_warning_naming_the_file(tmp_path):
    manifest = make_project(tmp_path)
    (tmp_path / "tests/test_a.py").write_text("def test_a(): assert True\n", encoding="utf-8")
    checks = cs.check_files(tmp_path, manifest)
    assert checks[0].status == cs.OK
    assert checks[1].status == cs.WARN and "tests/test_a.py" in checks[1].detail and "src/a.py" not in checks[1].detail


def test_windows_line_endings_do_not_count_as_a_difference(tmp_path):
    manifest = make_project(tmp_path)
    path = tmp_path / "src/a.py"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert statuses(cs.check_files(tmp_path, manifest)) == [cs.OK, cs.OK]
    assert cs.file_hash(path) == manifest["files"]["src/a.py"]


def test_leftover_chunk_py_is_flagged(tmp_path):
    manifest = make_project(tmp_path)
    (tmp_path / "src/chunk.py").write_text("old", encoding="utf-8")
    old = [c for c in cs.check_files(tmp_path, manifest) if c.name == "Old file"]
    assert old and old[0].status == cs.WARN and "chunker.py" in old[0].fix


def test_missing_manifest_is_a_failure(tmp_path):
    assert cs.load_manifest(tmp_path) is None
    check = cs.check_files(tmp_path, None)[0]
    assert check.status == cs.FAIL and "manifest.json" in check.detail


# --- data ---------------------------------------------------------------------------------------
def write_pdfs(tmp_path, names):
    (tmp_path / "data/raw").mkdir(parents=True, exist_ok=True)
    for name in names:
        (tmp_path / "data/raw" / name).write_bytes(b"%PDF")


def write_pages(tmp_path, doc_id, record):
    out = tmp_path / "data/processed"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{doc_id}.pages.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")


def test_missing_pdfs_are_reported_by_name(tmp_path):
    write_pdfs(tmp_path, cs.REQUIRED_PDFS[:3])
    first = cs.check_data(tmp_path)[0]
    assert first.status == cs.WARN and "3 of 4 found" in first.detail and "FY2026" in first.detail


def test_pdfs_not_yet_parsed_get_the_parse_command(tmp_path):
    write_pdfs(tmp_path, cs.REQUIRED_PDFS)
    checks = cs.check_data(tmp_path)
    assert checks[0].status == cs.OK
    assert checks[1].status == cs.WARN and "not parsed yet" in checks[1].detail and "parse.py parse" in checks[1].fix


def test_output_from_an_older_parser_is_detected(tmp_path):
    write_pdfs(tmp_path, cs.REQUIRED_PDFS[3:])
    write_pages(tmp_path, DOC, {k: v for k, v in GOOD_PAGE.items() if k != "removed_lines"})
    checks = cs.check_data(tmp_path)
    assert checks[1].status == cs.WARN and "older parse.py" in checks[1].detail and "--force" in checks[1].fix


def test_everything_in_place(tmp_path):
    write_pdfs(tmp_path, cs.REQUIRED_PDFS)
    for name in cs.REQUIRED_PDFS:
        write_pages(tmp_path, name[:-4], GOOD_PAGE)
    assert statuses(cs.check_data(tmp_path)) == [cs.OK, cs.OK]


def test_no_data_folder_at_all_is_only_a_warning(tmp_path):
    assert statuses(cs.check_data(tmp_path)) == [cs.WARN]


# --- .env ------------------------------------------------------------------------------------------
def test_env_file_states_and_the_key_is_never_shown(tmp_path):
    assert cs.check_env(tmp_path).status == cs.WARN and "Step 8" in cs.check_env(tmp_path).detail
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=\nLLM_BUDGET_USD=0.50\n", encoding="utf-8")
    assert cs.check_env(tmp_path).status == cs.WARN and "empty" in cs.check_env(tmp_path).detail
    for empty in ('ANTHROPIC_API_KEY=""\n', "ANTHROPIC_API_KEY=''\n", "ANTHROPIC_API_KEY =   \n", "# ANTHROPIC_API_KEY=sk-commented-out\n", "OTHER=1\n"):
        (tmp_path / ".env").write_text(empty + "LLM_BUDGET_USD=0.50\n", encoding="utf-8")
        assert cs.check_env(tmp_path).status == cs.WARN, empty
    (tmp_path / ".env").write_text('ANTHROPIC_API_KEY = "sk-ant-quoted"  # my key\n', encoding="utf-8")
    assert cs.check_env(tmp_path).status == cs.OK
    secret = "sk-ant-SECRET-VALUE-123"
    (tmp_path / ".env").write_text(f"ANTHROPIC_API_KEY={secret}\n", encoding="utf-8")
    check = cs.check_env(tmp_path)
    assert check.status == cs.OK and secret not in (check.detail + check.fix + check.name)


# --- test suite ----------------------------------------------------------------------------------------
def test_test_suite_outcomes(tmp_path):
    manifest = {"expected_tests": 240}
    ok = cs.check_tests(tmp_path, manifest, lambda root: (0, "...\n240 passed in 5.0s\n"))
    assert ok.status == cs.OK and "240 passed" in ok.detail
    wrong_count = cs.check_tests(tmp_path, manifest, lambda root: (0, "200 passed in 5.0s"))
    assert wrong_count.status == cs.WARN and "240 were expected" in wrong_count.detail
    failing = cs.check_tests(tmp_path, manifest, lambda root: (1, "1 failed, 239 passed in 5.0s"))
    assert failing.status == cs.FAIL and "1 failed" in failing.detail
    crashed = cs.check_tests(tmp_path, manifest, lambda root: (2, "ImportError: no module named x"))
    assert crashed.status == cs.FAIL
    nothing = cs.check_tests(tmp_path, manifest, lambda root: (0, ""))
    assert nothing.status == cs.FAIL and nothing.detail == "no output"


def test_tests_are_skipped_when_pytest_is_missing():
    check = cs.check_tests(Path("."), {}, lambda root: (_ for _ in ()).throw(AssertionError("must not run")), pytest_installed=False)
    assert check.status == cs.WARN and "skipped" in check.detail


def test_no_expected_count_means_no_count_warning(tmp_path):
    assert cs.check_tests(tmp_path, {}, lambda root: (0, "7 passed in 1s")).status == cs.OK


# --- the whole run ----------------------------------------------------------------------------------------
def test_run_checks_includes_the_test_suite_only_when_asked(tmp_path):
    make_project(tmp_path)
    runner = lambda root: (0, "5 passed in 0.1s")
    with_tests = cs.run_checks(tmp_path, run_tests=True, test_runner=runner)
    without = cs.run_checks(tmp_path, run_tests=False, test_runner=runner)
    assert with_tests[-1].name == "Test suite" and with_tests[-1].status == cs.OK
    assert all(c.name != "Test suite" for c in without)
    assert len(with_tests) == len(without) + 1


def test_report_format_and_summary(tmp_path):
    report = cs.format_report([cs.Check(cs.OK, "A", "fine"), cs.Check(cs.WARN, "B", "hmm", "do this"),
                               cs.Check(cs.FAIL, "C", "bad", "fix that")])
    assert "[OK  ] A: fine" in report and "[WARN] B: hmm" in report and "[FAIL] C: bad" in report
    assert "-> do this" in report and "-> fix that" in report
    assert "1 ok, 1 warning(s), 1 failure(s)" in report and "NOT complete" in report
    clean = cs.format_report([cs.Check(cs.OK, "A", "fine", "never shown")])
    assert "never shown" not in clean and "Setup is complete" in clean


def test_command_line_exit_codes(tmp_path, capsys):
    make_project(tmp_path)
    assert cs.main(["--root", str(tmp_path), "--no-tests"]) == 0               # warnings only
    assert "Setup is complete" in capsys.readouterr().out
    (tmp_path / "src/a.py").unlink()
    assert cs.main(["--root", str(tmp_path), "--no-tests"]) == 1
    assert "Setup is NOT complete" in capsys.readouterr().out
