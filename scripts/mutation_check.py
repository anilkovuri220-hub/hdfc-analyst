"""
mutation_check.py - break the code on purpose, one small way at a time, and confirm the tests notice.

Each mutant swaps one snippet of source for a wrong one. If the tests still pass, the tests are too
weak (a "survivor"). Safeguards that make the result trustworthy:
  * every test run gets its own empty bytecode cache (Python can otherwise reuse a stale compiled
    copy when an edited file keeps the same size within the same second);
  * a mutant that is not valid Python is reported as INVALID, never as "caught";
  * the original file is always restored byte for byte, even if the run is interrupted. While a module
    is being checked, a backup sits next to it (file.py.orig); if a run is killed outright, the next run
    puts every file back before doing anything else;
  * the baseline (unmodified code) must pass first.

Usage (from the project root):
    python scripts/mutation_check.py                 # every module
    python scripts/mutation_check.py search embed    # chosen modules
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# module -> (source file, test files, [(description, old snippet, replacement)])
MUTANTS: dict[str, tuple[str, list[str], list[tuple[str, str, str]]]] = {
    "parse": ("src/parse.py", ["tests/test_parse.py"], [
        ("footnote protection off", "text = _protect_superscripts(text)", "text = text"),
        ("header/footer removal never triggers", "BOILERPLATE_SHARE = 0.30", "BOILERPLATE_SHARE = 1.5"),
        ("rupee H fix off", "text = _RUPEE_H_RE.sub(_fix_rupee_h, text)", "text = text"),
        ("rupee backtick fix off", r'''text = re.sub(r"`\s*(?=\d)", "\u20b9 ", text)''', "text = text"),
        ("find: trailing word boundary dropped", r'''rf"(?<!\w){words}(?!\w)"''', r'''rf"(?<!\w){words}"'''),
        ("find: leading word boundary dropped", r'''rf"(?<!\w){words}(?!\w)"''', r'''rf"{words}(?!\w)"'''),
        ("page numbers off by one", '"pdf_page": pdf_page,', '"pdf_page": pdf_page + 1,'),
        ("low-text threshold zero", "LOW_TEXT_CHARS = 50", "LOW_TEXT_CHARS = 0"),
        ("digit-only headings allowed", "and not text.isdigit()", ""),
        ("unchanged files never skipped", "and not args.force", "and False"),
        ("unicode escaped in JSONL", "ensure_ascii=False", "ensure_ascii=True"),
        ("any numeric line stripped", "            if not is_page_number:\n                continue",
         "            if False:\n                continue"),
        ("page offset without support check", "return offset if support / n_pages >= BOILERPLATE_SHARE else None", "return offset"),
        ("any number counts as the page number", "and page_offset is not None and int(token) == pdf_page + page_offset",
         "and page_offset is not None"),
        ("removed lines not recorded", "        removed.append(token)", "        pass"),
        ("offset sign wrong", "offsets.add(int(token) - pdf_page)", "offsets.add(int(token) + pdf_page)"),
        ("no digit guard on page numbers", "token.isdigit() and len(token) <= 4\n                and page_offset",
         "True\n                and page_offset"),
        ("duplicate-file check off", 'row.get("sha256") == sha]', 'row.get("sha256") == "never"]'),
        ("year check ignores removed headers", r'''rec["text"] + "\n" + "\n".join(rec.get("removed_lines", []))''', 'rec["text"]'),
        ("non-consecutive years accepted", "if second == (first + 1) % 100:", "if True:"),
        ("wrong expected year label", 'return f"{fiscal_year - 1}-{str(fiscal_year)[-2:]}"',
         'return f"{fiscal_year}-{str(fiscal_year + 1)[-2:]}"'),
        ("year check applied to every doc type", 'doc_type != "annual_report"', "False"),
        ("year mismatch never reported", 'if check and check["ok"] is False:', "if False:"),
    ]),
    "chunker": ("src/chunker.py", ["tests/test_chunker.py"], [
        ("children can exceed child_max", "split_long(line, cfg.child_max)", "split_long(line, cfg.parent_max)"),
        ("tiny tail never merged", "if len(groups) >= 2 and _size(groups[-1]) < min_chars and", "if False and"),
        ("heading split off", "or (heading_split_min is not None and atom.is_heading and size >= heading_split_min)", ""),
        ("heading not carried across pages", "atoms, heading = page_atoms(page, heading, cfg)",
         "atoms, _h = page_atoms(page, '', cfg)"),
        ("nothing is document-level", "def is_document_level(norm: str) -> bool:",
         "def is_document_level(norm: str) -> bool:\n        return False"),
        ("page numbers become section labels", "if norm and not NUMERIC_ONLY_RE.match(norm):", "if norm:"),
        ("low-text pages not skipped", 'if (cfg.skip_low_text and page.get("low_text")) or not atoms:', "if not atoms:"),
        ("chunk page number wrong", '"pdf_page": page["pdf_page"],', '"pdf_page": page["pdf_page"] + 1,'),
        ("table tag never applied", 'if digit_ratio(c_text) >= cfg.table_digit_ratio else "text"', 'if False else "text"'),
        ("header drops the fiscal year", 'year = f"FY{page[', 'year = f"" if True else f"FY{page['),
        ("embed text loses its header", r'''"embed_text": f"{header}\n{c_text}",''', '"embed_text": c_text,'),
        ("chunk ids not unique", 'f"{parent_id}:c{j}"', 'f"{parent_id}:c0"'),
        ("no label carry-forward", "elif last_label_page is not None and pdf_page - last_label_page <= cfg.label_carry_pages:",
         "elif False:"),
        ("label carry-forward never expires", "pdf_page - last_label_page <= cfg.label_carry_pages", "True"),
        ("document-level needs only the start", "and (max(pages_seen) - first) / span >= cfg.doc_level_end_frac)", ")"),
        ("document-level needs only the end", "return ((min(pages_seen) - first) / span <= cfg.doc_level_start_frac\n                and ",
         "return (True\n                and "),
    ]),
    "evaluate": ("src/evaluate.py", ["tests/test_evaluate.py"], [
        ("evidence terms never checked", "if _flat(term) not in combined:", "if False:"),
        ("duplicate ids allowed", "if rid in seen_ids:", "if False:"),
        ("unknown categories allowed", 'if row["category"] not in CATEGORIES:', "if False:"),
        ("abstain rows may list pages", 'if row["expected_pages"]:\n                errors.append(f"{rid}: {row[',
         'if False:\n                errors.append(f"{rid}: {row['),
        ("abstain flag not required", 'if row["category"] == "abstain" and not row["must_abstain"]:', "if False:"),
        ("must_abstain on a normal row allowed", 'if row["must_abstain"]:\n            errors.append',
         "if False:\n            errors.append"),
        ("missing page not an error", 'elif text == "":', "elif False:"),
        ("unparsed document reported per page", 'if ref.get("doc_id") not in unparsed:', "if True:"),
        ("verified rows need no evidence", 'if row["verified"] and not row["evidence_terms"]:', "if False:"),
        ("empty answer not flagged", 'if not str(row["expected_answer"]).strip():', "if False:"),
        ("errors do not fail the command", "return 1 if errors else 0", "return 0"),
        ("bad JSON line number wrong", 'errors.append(f"line {number}: not valid JSON', 'errors.append(f"line {number + 1}: not valid JSON'),
        ("suggest ignores existing pages", 'or row.get("expected_pages"):', ":"),
        ("evidence match is case sensitive", 'return " ".join(text.split()).lower()', 'return " ".join(text.split())'),
        ("rank counted from zero", "for rank, result in enumerate(results, start=1):\n        if (result.doc_id",
         "for rank, result in enumerate(results, start=0):\n        if (result.doc_id"),
        ("hit rate ignores misses", 'hits = sum(1 for i in items if i["rank"] is not None)', "hits = len(items)"),
        ("mrr uses rank instead of 1/rank", 'mrr = sum(1 / i["rank"] for i in items if i["rank"]) / n if n else 0.0',
         'mrr = sum(i["rank"] for i in items if i["rank"]) / n if n else 0.0'),
        ("abstain questions scored for retrieval",
         'if row.get("category") in NO_EVIDENCE_CATEGORIES or not row.get("expected_pages"):\n            continue',
         'if not row.get("expected_pages"):\n            continue'),
        ("only-verified ignored", 'if only_verified and not row.get("verified"):', "if False:"),
        ("year never inferred", 'elif infer_year and infer_fiscal_years(row["question"]):', "elif False:"),
        ("docs filter ignored", 'if filter_docs and row.get("docs"):', "if False:"),
        ("k ignored", 'output = searcher.search(row["question"], top_n=k, **filters)',
         'output = searcher.search(row["question"], top_n=50, **filters)'),
        ("found counts every expected page", '"found": len(found), "expected": len(expected),',
         '"found": len(expected), "expected": len(expected),'),
        ("unverified warning dropped", "    if unverified:\n        lines.append", "    if False:\n        lines.append"),
        ("misses not explained", 'if not item["rank"]:\n            lines.append(f"       got:',
         'if False:\n            lines.append(f"       got:'),
        ("nothing to score is not an error", 'or drop --only-verified.")\n        return 1',
         'or drop --only-verified.")\n        return 0'),
    ]),
    "embed": ("src/embed.py", ["tests/test_index.py"], [
        ("vectors not normalised", "return (vectors / norms).astype(np.float32)", "return vectors"),
        ("queries embedded as documents", "np.array(list(self._model.query_embed(texts)))", "np.array(list(self._model.embed(texts)))"),
        ("documents embedded as queries", "np.array(list(self._model.embed(texts, batch_size=batch_size)))",
         "np.array(list(self._model.query_embed(texts)))"),
        ("real model library imported at load", "import numpy as np", "import numpy as np\nimport fastembed"),
    ]),
    "indexer": ("src/indexer.py", ["tests/test_index.py"], [
        ("model mismatch not refused", 'if meta["model"] != embedder.name or', "if False and"),
        ("dimension mismatch not refused", 'or meta["dim"] != getattr(embedder, "dim", meta["dim"])', ""),
        ("inconsistent files accepted", 'if len(chunks) != vectors.shape[0] or vectors.shape[0] != meta["count"]:', "if False:"),
        ("batches stacked in the wrong order", "np.vstack(batches)", "np.vstack(batches[::-1])"),
        ("documents re-ordered", "for doc_id in doc_ids:\n        chunks.extend", "for doc_id in sorted(doc_ids):\n        chunks.extend"),
        ("progress never reported", "        if progress:\n            progress(", "        if False:\n            progress("),
        ("empty build allowed", "if not chunks:", "if False:"),
    ]),
    "check_setup": ("scripts/check_setup.py", ["tests/test_check_setup.py"], [
        ("too-old Python accepted", "if tuple(version[:2]) >= MIN_PYTHON:", "if True:"),
        ("inactive virtual environment not warned", "if prefix != base_prefix:", "if True:"),
        ("a missing needed library only warns", 'status = FAIL if needed == "now" else WARN', "status = WARN"),
        ("a missing later library fails", 'status = FAIL if needed == "now" else WARN', "status = FAIL"),
        ("missing files not detected", 'missing = [rel for rel in [*manifest["files"], *EXTRA_REQUIRED_FILES] if not (root / rel).exists()]',
         "missing = []"),
        ("missing optional files fail the setup", 'Check(WARN, "Optional files"', 'Check(FAIL, "Optional files"'),
        ("missing optional files not reported", "if optional_missing:", "if False:"),
        ("template treated as required", 'EXTRA_REQUIRED_FILES = ["eval/golden.jsonl"]', 'EXTRA_REQUIRED_FILES = ["eval/golden.jsonl", ".env.example"]'),
        ("older file versions not detected", "if (root / rel).exists() and file_hash(root / rel) != digest]", "if False]"),
        ("line endings change the hash", r'''path.read_bytes().replace(b"\r\n", b"\n")''', "path.read_bytes()"),
        ("leftover chunk.py ignored", 'if (root / "src/chunk.py").exists():', "if False:"),
        ("old parser output not detected", "if not PAGE_FIELDS <= set(first):", "if False:"),
        ("unparsed documents not detected", "if not pages.exists():", "if False:"),
        ("empty API key accepted", "if not value:", "if False:"),
        ("commented-out API key accepted", r'''r"^[ \t]*ANTHROPIC_API_KEY[ \t]*=''', r'''r"ANTHROPIC_API_KEY[ \t]*='''),
        ("API key value printed", 'return Check(OK, ".env file", "exists and ANTHROPIC_API_KEY is set (value not shown)")',
         'return Check(OK, ".env file", f"ANTHROPIC_API_KEY={value}")'),
        ("failing tests not a failure", "if code != 0 or failed or not passed:", "if False:"),
        ("wrong test count not warned", "if expected and int(passed.group(1)) != expected:", "if False:"),
        ("tests run when told to skip", "if run_tests:", "if True:"),
        ("exit code ignores failures", "return 1 if any(c.status == FAIL for c in checks) else 0", "return 0"),
    ]),
    "ask": ("src/ask.py", ["tests/test_ask.py"], [
        ("declined questions still reach the model", 'if verdict.action == "decline":', "if False:"),
        ("injection flags lost", "answer.flags.extend(verdict.flags)", "pass"),
        ("year filter never inferred", "years = fiscal_years or infer_fiscal_years(question)", "years = fiscal_years"),
        ("explicit years ignored", "years = fiscal_years or infer_fiscal_years(question)", "years = infer_fiscal_years(question)"),
        ("evidence check skipped", "if not evidence.ok:", "if False:"),
        ("no-evidence outcome mislabelled", "answer.text, answer.outcome = NO_EVIDENCE_MESSAGE, NO_EVIDENCE",
         "answer.text, answer.outcome = NO_EVIDENCE_MESSAGE, ANSWERED"),
        ("budget check skipped", "self.ledger.check(self.model, SYSTEM_PROMPT + user_message, self.max_tokens)", "pass"),
        ("budget problems crash", "except (BudgetExceeded, ValueError, RuntimeError) as exc:", "except BudgetExceeded as exc:"),
        ("model errors crash", "answer.flags.append(LLM_ERROR)", "raise"),
        ("authentication errors get a generic message", 'if name == "AuthenticationError":', "if False:"),
        ("system prompt not sent", "system=SYSTEM_PROMPT,", 'system="",'),
        ("reply length limit ignored", "max_tokens=self.max_tokens,", "max_tokens=1,"),
        ("passages missing from the prompt", r'''blocks = [f"[{r.citation}] {r.header}\n{r.text}" for r in results]''',
         r'''blocks = [f"[{r.citation}] {r.header}" for r in results]'''),
        ("real cost never recorded", "cost = self.ledger.record(self.model, tokens_in, tokens_out)", "cost = 0.0"),
        ("answer checks dropped", "answer.flags.extend(check.flags)", "pass"),
        ("abstentions not recognised", "if is_abstention(raw):", "if False:"),
        ("cut-off answers not flagged", 'if getattr(response, "stop_reason", None) == "max_tokens":', "if False:"),
        ("turn counter stuck", "self._turns[session_id] = self._turns.get(session_id, 0) + 1", "self._turns[session_id] = 1"),
        ("model time not measured", "t_llm = time.perf_counter() - llm_start", "t_llm = 0.0"),
        ("config version never changes", 'recipe = f"{SYSTEM_PROMPT}|{model}|{top_n}|{max_tokens}|{guard}"', 'recipe = "x"'),
        ("logging failure loses the answer",
         'answer.log_error = (answer.log_error + "; " if answer.log_error else "") + f"{type(exc).__name__}: {exc}"', "raise"),
        ("missing API key not detected", 'if not os.environ.get("ANTHROPIC_API_KEY", "").strip():', "if False:"),
        ("failures exit with success", "return 1 if answer.outcome in (BUDGET, ERROR) else 0", "return 0"),
        ("spend not shown in the footer", "    if spend:\n", "    if False:\n"),
    ]),
    "app": ("app.py", ["tests/test_app.py"], [
        ("spend not shown", r'''st.write(f"Spent so far: ${spent:.4f} of ${cap:.2f}".replace("$", "\\$"))''', "pass"),
        ("spend problems crash", "except (ValueError, RuntimeError) as exc:", "except KeyError as exc:"),
        ("chosen years not passed on", "fiscal_years=chosen or None", "fiscal_years=None"),
        ("session changes on every message", 'st.session_state.setdefault("session_id", uuid.uuid4().hex[:12])',
         'st.session_state["session_id"] = uuid.uuid4().hex[:12]'),
        ("dollar signs not escaped", r'''return text.replace("$", "\\$")''', "return text"),
        ("warnings hidden", "for note in answer.warnings:", "for note in []:"),
        ("errors not shown as errors", "if answer.outcome in (BUDGET, ERROR):", "if False:"),
        ("declined answers not shown as notes", "elif answer.outcome in (DECLINED, NO_EVIDENCE):", "elif False:"),
        ("cited pages hidden", "if pages and answer.outcome in (ANSWERED, ABSTAINED):", "if False:"),
        ("details panel missing", "    render_details(answer)\n", "    pass\n"),
        ("filter not described", "if answer.filters:", "if False:"),
        ("model usage not described", "if answer.usage:", "if False:"),
        ("long passages not cut", "preview = source.text[:PASSAGE_PREVIEW_CHARS] +", "preview = source.text +"),
        ("thumbs-up stored as thumbs-down", "args=(asker, answer.log_id, 1))", "args=(asker, answer.log_id, -1))"),
        ("can rate twice", "if answer.log_id in st.session_state.rated:", "if False:"),
        ("thumbs shown for unlogged turns", "if answer.log_id is None or asker.log_path is None:", "if False:"),
        ("new chat does not clear", "st.session_state.messages = []\n        st.rerun()", "pass\n        st.rerun()"),
        ("examples stay after chatting", "if not st.session_state.messages:\n    st.write", "if True:\n    st.write"),
        ("example click ignored", "st.session_state.pending = example", "pass"),
        ("history not shown", "for message in st.session_state.messages:", "for message in []:"),
        ("setup problems crash the page", "except SetupError as exc:", "except KeyError as exc:"),
    ]),
    "search": ("src/search.py", ["tests/test_search.py", "tests/test_evaluate.py"], [
        ("filter ignored by vector search", "dense = _top_indices(sims, k_dense, mask)",
         "dense = _top_indices(sims, k_dense, np.ones(len(sims), dtype=bool))"),
        ("filter ignored by keyword search",
         "kw_scores = self.bm25.scores(query, mask)\n        keyword = _top_indices(kw_scores, k_bm25, mask & (kw_scores > 0))",
         "kw_scores = self.bm25.scores(query)\n        keyword = _top_indices(kw_scores, k_bm25, kw_scores > 0)"),
        ("rank fusion uses the raw rank", "fused[idx] += 1.0 / (rrf_k + rank)", "fused[idx] += rank"),
        ("keyword search skipped", '(("dense", dense), ("bm25", keyword))', '(("dense", dense),)'),
        ("vector search skipped", '(("dense", dense), ("bm25", keyword))', '(("bm25", keyword),)'),
        ("children not grouped under parents", 'groups.setdefault(chunk["parent_id"], {', 'groups.setdefault(chunk["chunk_id"], {'),
        ("child text returned instead of parent", 'header=parent["header"], text=parent["text"],',
         'header=parent["header"], text=best_child["text"],'),
        ("numbers split into pieces", 'TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")', 'TOKEN_RE = re.compile(r"[a-z0-9]+")'),
        ("unknown filter ignored", 'raise ValueError(f"Unknown filter {name!r}; use one of {FILTER_FIELDS}")', "continue"),
        ("top_n not applied", "[:top_n]", "[:100]"),
        ("dense score takes the minimum", 'group["dense"] = max(group["dense"], float(sims[idx]))',
         'group["dense"] = min(group["dense"], float(sims[idx]))'),
        ("keyword score not tracked", 'group["keyword"] = max(group["keyword"], float(kw_scores[idx]))', "pass"),
        ("empty query not handled", "if not query.strip():\n            return SearchOutput([], timings)",
         "if False:\n            return SearchOutput([], timings)"),
        ("idf is constant", "idf = math.log(1 + (self.n - len(postings) + 0.5) / (len(postings) + 0.5))", "idf = 1.0"),
        ("no length normalisation", "def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):",
         "def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.0):"),
        ("ties broken by reverse position", "order = np.lexsort((candidates, -scores[candidates]))",
         "order = np.lexsort((-candidates, -scores[candidates]))"),
        ("embed timing not recorded", 'timings["embed"] = time.perf_counter() - t', "pass"),
        ("dense timing copied from embed", 'timings["dense"] = time.perf_counter() - t', 'timings["dense"] = timings["embed"]'),
        ("FY short form not parsed", "years.add(int(value) if len(value) == 4 else 2000 + int(value))", "years.add(int(value))"),
        ("non-consecutive year ranges accepted",
         "if second == (first + 1) % 100:               # a fiscal year spans two consecutive calendar years", "if True:"),
        ("range year off by one", "years.add(first + 1)", "years.add(first)"),
        ("bare years accepted", r'''r"\bFY\s?(20\d{2}|\d{2})\b"''', r'''r"\b(?:FY\s?)?(20\d{2}|\d{2})\b"'''),
        ("CLI ignores the inferred year", "year = args.year or infer_fiscal_years(args.query) or None", "year = args.year or None"),
        ("CLI inferred year beats the explicit one", "year = args.year or infer_fiscal_years(args.query) or None",
         "year = infer_fiscal_years(args.query) or args.year or None"),
    ]),
}


def run_tests(test_files: list[str]) -> int:
    """Run pytest with a brand-new, empty bytecode cache so no stale compiled copy can be reused."""
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, PYTHONPYCACHEPREFIX=cache, PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *test_files],
            cwd=ROOT, capture_output=True, text=True, env=env,
        )
    return proc.returncode


def backup_path(path: Path) -> Path:
    return path.with_name(path.name + ".orig")


def recover_interrupted(root: Path = ROOT, table: dict = None) -> list[str]:
    """If an earlier run was killed part-way, put every file it was editing back exactly as it was."""
    restored = []
    for source, _tests, _mutants in (table or MUTANTS).values():
        path = root / source
        backup = backup_path(path)
        if backup.exists():
            path.write_bytes(backup.read_bytes())
            backup.unlink()
            restored.append(source)
    return restored


def check_module(name: str, root: Path = ROOT, table: dict = None, runner=run_tests) -> dict[str, list[str]]:
    source, tests, mutants = (table or MUTANTS)[name]
    path = root / source
    original = path.read_bytes()
    text = original.decode("utf-8").replace("\r\n", "\n")
    backup = backup_path(path)
    outcome: dict[str, list[str]] = {"caught": [], "survived": [], "invalid": [], "not_found": []}
    backup.write_bytes(original)                 # lets the NEXT run repair the file if this one is killed
    try:
        if runner(tests) != 0:
            raise SystemExit(f"{name}: the unmodified code does not pass its tests; fix that first.")
        for description, old, new in mutants:
            if old not in text:
                outcome["not_found"].append(description)
                print(f"  NOT FOUND  {description}")
                continue
            mutated = text.replace(old, new, 1)
            try:
                compile(mutated, source, "exec")
            except SyntaxError:
                outcome["invalid"].append(description)
                print(f"  INVALID    {description}")
                continue
            path.write_bytes(mutated.encode("utf-8"))
            caught = runner(tests) != 0
            path.write_bytes(original)
            outcome["caught" if caught else "survived"].append(description)
            print(f"  {'caught    ' if caught else 'SURVIVED  '} {description}")
    finally:
        path.write_bytes(original)               # always leave the file exactly as it was
        backup.unlink(missing_ok=True)
    return outcome


def main(argv: list[str]) -> int:
    restored = recover_interrupted()
    if restored:
        print("Restored files left changed by an interrupted run: " + ", ".join(restored))
    names = argv or list(MUTANTS)
    unknown = [n for n in names if n not in MUTANTS]
    if unknown:
        print(f"Unknown module(s): {unknown}. Choose from: {list(MUTANTS)}")
        return 2
    failed = False
    for name in names:
        print(f"\n{name} ({MUTANTS[name][0]})")
        result = check_module(name)
        total = sum(len(v) for v in result.values())
        print(f"  -> {len(result['caught'])}/{total} caught")
        failed |= bool(result["survived"] or result["invalid"] or result["not_found"])
    print("\nALL MUTANTS CAUGHT" if not failed else "\nSOME MUTANTS WERE NOT CAUGHT: see the lines above")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
