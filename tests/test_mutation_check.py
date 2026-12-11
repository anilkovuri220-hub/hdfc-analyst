"""Tests for scripts/mutation_check.py: it must never leave a source file damaged. Run with: pytest -v"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import mutation_check as mc  # noqa: E402

ORIGINAL = "def f():\n    return 1\n"


def make_root(tmp_path, mutants=None):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/mod.py").write_text(ORIGINAL, encoding="utf-8", newline="\n")
    table = {"mod": ("src/mod.py", ["tests/test_mod.py"], mutants or [("returns two", "return 1", "return 2")])}
    return tmp_path, table


def read(root):
    return (root / "src/mod.py").read_text(encoding="utf-8")


def test_a_caught_mutant_is_reported_and_the_file_is_restored(tmp_path):
    root, table = make_root(tmp_path)
    seen = []

    def runner(tests):
        seen.append(read(root))
        return 0 if "return 1" in read(root) else 1          # the tests pass on good code and fail on the mutant

    outcome = mc.check_module("mod", root, table, runner)
    assert outcome["caught"] == ["returns two"] and not outcome["survived"]
    assert seen == [ORIGINAL, "def f():\n    return 2\n"]       # baseline first, then the mutated code
    assert read(root) == ORIGINAL and not (root / "src/mod.py.orig").exists()


def test_a_survivor_is_reported(tmp_path):
    root, table = make_root(tmp_path)
    assert mc.check_module("mod", root, table, lambda tests: 0)["survived"] == ["returns two"]
    assert read(root) == ORIGINAL


def test_missing_targets_and_invalid_mutants_are_reported_not_run(tmp_path):
    root, table = make_root(tmp_path, [("absent", "return 99", "return 2"), ("broken", "return 1", "return (")])
    runs = []
    outcome = mc.check_module("mod", root, table, lambda tests: runs.append(1) or 0)
    assert outcome["not_found"] == ["absent"] and outcome["invalid"] == ["broken"]
    assert len(runs) == 1                                       # only the baseline run: nothing invalid was tested
    assert read(root) == ORIGINAL


def test_a_failing_baseline_stops_the_check(tmp_path):
    root, table = make_root(tmp_path)
    with pytest.raises(SystemExit, match="does not pass its tests"):
        mc.check_module("mod", root, table, lambda tests: 1)
    assert read(root) == ORIGINAL and not (root / "src/mod.py.orig").exists()


def test_an_interruption_during_a_run_still_restores_the_file(tmp_path):
    root, table = make_root(tmp_path)
    calls = []

    def runner(tests):
        calls.append(1)
        if len(calls) == 2:                                    # the first mutated run
            raise KeyboardInterrupt
        return 0

    with pytest.raises(KeyboardInterrupt):
        mc.check_module("mod", root, table, runner)
    assert read(root) == ORIGINAL and not (root / "src/mod.py.orig").exists()


def test_a_backup_exists_while_a_module_is_being_checked(tmp_path):
    root, table = make_root(tmp_path)
    during = []
    mc.check_module("mod", root, table, lambda tests: during.append((root / "src/mod.py.orig").read_text(encoding="utf-8")) or 0)
    assert set(during) == {ORIGINAL}


def test_a_run_that_was_killed_outright_is_repaired_by_the_next_run(tmp_path):
    root, table = make_root(tmp_path)
    (root / "src/mod.py.orig").write_text(ORIGINAL, encoding="utf-8", newline="\n")     # left behind by the killed run
    (root / "src/mod.py").write_text("def f():\n    return 2\n", encoding="utf-8")        # ... along with a mutated file
    assert mc.recover_interrupted(root, table) == ["src/mod.py"]
    assert read(root) == ORIGINAL and not (root / "src/mod.py.orig").exists()
    assert mc.recover_interrupted(root, table) == []                                    # nothing left to repair


def test_windows_line_endings_are_preserved_exactly(tmp_path):
    root, table = make_root(tmp_path)
    original = b"def f():\r\n    return 1\r\n"
    (root / "src/mod.py").write_bytes(original)
    mc.check_module("mod", root, table, lambda tests: 0)
    assert (root / "src/mod.py").read_bytes() == original


def test_every_defined_target_exists_in_the_project():
    """If a source file changes shape, a stale mutant would silently stop testing anything."""
    for name, (source, tests, mutants) in mc.MUTANTS.items():
        text = (mc.ROOT / source).read_text(encoding="utf-8").replace("\r\n", "\n")
        assert all((mc.ROOT / t).exists() for t in tests), name
        missing = [desc for desc, old, new in mutants if old not in text]
        assert missing == [], f"{name}: {missing}"
