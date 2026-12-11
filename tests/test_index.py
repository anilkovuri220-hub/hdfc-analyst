"""Tests for src/embed.py and src/indexer.py. Run with:  pytest -v"""

import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import embed
import indexer
from helpers import CORPUS, DOC25, DOC26, write_chunked_corpus

ROOT = Path(__file__).resolve().parent.parent


# =========================================================================== #
# embed.py: the stand-in embedder
# =========================================================================== #
def test_stub_shapes_dtype_and_unit_length():
    vecs = embed.HashEmbedder().embed_documents(["net interest margin", "gross npa ratio", ""])
    assert vecs.shape == (3, 512) and vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs[:2], axis=1), 1.0, atol=1e-5)
    assert np.all(vecs[2] == 0)                                     # empty text stays a zero vector


def test_stub_is_deterministic_and_handles_empty_input():
    e = embed.HashEmbedder()
    assert np.array_equal(e.embed_documents(["same text"]), e.embed_documents(["same text"]))
    assert e.embed_documents([]).shape == (0, 512)


def test_stub_similarity_follows_shared_words_and_queries_match_documents():
    e = embed.HashEmbedder()
    a, b, c = e.embed_documents(["net interest margin was strong", "net interest margin improved", "branch network grew"])
    assert float(a @ b) > float(a @ c)
    assert np.array_equal(e.embed_queries(["x y"]), e.embed_documents(["x y"]))


def test_normalize_rows():
    out = embed.normalize_rows(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(out[0], [0.6, 0.8]) and np.all(out[1] == 0)


def test_get_embedder_by_name_and_environment(monkeypatch):
    assert isinstance(embed.get_embedder("stub"), embed.HashEmbedder)
    monkeypatch.setenv("EMBED_MODEL", "stub")
    assert isinstance(embed.get_embedder(), embed.HashEmbedder)


def test_importing_embed_does_not_load_the_real_model_library():
    code = "import sys; sys.path.insert(0, 'src'); import embed; embed.get_embedder('stub'); print('fastembed' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.stdout.strip() == "False", out.stderr


# =========================================================================== #
# embed.py: the real-model adapter, tested with a fake fastembed library
# =========================================================================== #
@pytest.fixture()
def fake_fastembed(monkeypatch):
    calls = {"embed": [], "query_embed": []}

    class FakeTextEmbedding:
        def __init__(self, model_name):
            self.model_name = model_name

        def embed(self, documents, batch_size=256):
            calls["embed"].append((list(documents), batch_size))
            return (np.array([float(len(d)), 1.0, 2.0], dtype=np.float64) for d in documents)

        def query_embed(self, query):
            calls["query_embed"].append(list(query))
            return (np.array([5.0, float(len(q)), 0.0], dtype=np.float64) for q in query)

    module = types.ModuleType("fastembed")
    module.TextEmbedding = FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", module)
    return calls


def test_fastembed_adapter_uses_the_right_method_for_documents_and_queries(fake_fastembed):
    e = embed.get_embedder("some/model")
    assert e.name == "some/model" and e.dim == 3
    docs = e.embed_documents(["abc", "de"], batch_size=8)
    qs = e.embed_queries(["question"])
    assert docs.shape == (2, 3) and qs.shape == (1, 3) and docs.dtype == np.float32
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-5)
    assert fake_fastembed["embed"][-1] == (["abc", "de"], 8)
    assert fake_fastembed["query_embed"] == [["question"]]


def test_fastembed_adapter_handles_empty_input(fake_fastembed):
    e = embed.get_embedder("some/model")
    assert e.embed_documents([]).shape == (0, 3) and e.embed_queries([]).shape == (0, 3)


# =========================================================================== #
# indexer.py
# =========================================================================== #
@pytest.fixture()
def corpus(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    doc_ids = write_chunked_corpus(tmp_path / "data/processed")
    return doc_ids


def test_discover_doc_ids(corpus):
    assert indexer.discover_doc_ids(Path("data/processed")) == [DOC25, DOC26]
    assert indexer.discover_doc_ids(Path("missing")) == []


def test_build_writes_three_files_with_aligned_rows(corpus):
    meta = indexer.build_index(corpus, embed.HashEmbedder())
    assert meta["model"] == "stub" and meta["dim"] == 512 and meta["count"] == len(CORPUS)
    index = indexer.load_index(embed.HashEmbedder())
    assert index.vectors.shape == (len(CORPUS), 512) and len(index.chunks) == len(CORPUS)
    for path in ("vectors.npy", "chunks.jsonl", "index_meta.json"):
        assert (indexer.INDEX_DIR / path).exists()
    # row i of the vectors really is the embedding of chunk i
    expected = embed.HashEmbedder().embed_documents([c["embed_text"] for c in index.chunks])
    assert np.allclose(index.vectors, expected)
    assert index.meta["docs"] == corpus


def test_documents_are_indexed_in_the_order_given(corpus):
    indexer.build_index([DOC26, DOC25], embed.HashEmbedder())
    chunks = indexer.load_index(embed.HashEmbedder()).chunks
    assert chunks[0]["doc_id"] == DOC26 and chunks[-1]["doc_id"] == DOC25


def test_batch_size_does_not_change_the_result_and_progress_is_reported(corpus):
    seen = []
    indexer.build_index(corpus, embed.HashEmbedder(), batch_size=1, progress=lambda d, t: seen.append((d, t)))
    one_by_one = indexer.load_index(embed.HashEmbedder()).vectors
    indexer.build_index(corpus, embed.HashEmbedder(), batch_size=64)
    assert np.array_equal(one_by_one, indexer.load_index(embed.HashEmbedder()).vectors)
    assert seen[0] == (1, len(CORPUS)) and seen[-1] == (len(CORPUS), len(CORPUS))


def test_build_is_repeatable(corpus):
    indexer.build_index(corpus, embed.HashEmbedder())
    first = indexer.load_index(embed.HashEmbedder())
    indexer.build_index(corpus, embed.HashEmbedder())
    second = indexer.load_index(embed.HashEmbedder())
    assert np.array_equal(first.vectors, second.vectors) and first.chunks == second.chunks


def test_loading_with_a_different_model_is_refused(corpus):
    indexer.build_index(corpus, embed.HashEmbedder())

    class OtherModel(embed.HashEmbedder):
        name = "some/other-model"

    with pytest.raises(indexer.IndexMismatchError, match="some/other-model"):
        indexer.load_index(OtherModel())


def test_loading_with_a_different_vector_size_is_refused(corpus):
    indexer.build_index(corpus, embed.HashEmbedder())

    class WiderStub(embed.HashEmbedder):
        dim = 768

    with pytest.raises(indexer.IndexMismatchError):
        indexer.load_index(WiderStub())


def test_inconsistent_index_files_are_refused(corpus):
    indexer.build_index(corpus, embed.HashEmbedder())
    chunks_file = indexer.INDEX_DIR / "chunks.jsonl"
    lines = chunks_file.read_text(encoding="utf-8").splitlines()
    chunks_file.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(indexer.IndexMismatchError, match="disagree"):
        indexer.load_index(embed.HashEmbedder())


def test_missing_index_and_empty_build_raise(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="indexer.py build"):
        indexer.load_index(embed.HashEmbedder())
    with pytest.raises(ValueError, match="No chunks"):
        indexer.build_index([], embed.HashEmbedder())
    with pytest.raises(FileNotFoundError):
        indexer.build_index(["NOT_CHUNKED_FY2026"], embed.HashEmbedder())


def test_unicode_survives_in_the_index(corpus):
    indexer.build_index(corpus, embed.HashEmbedder())
    raw = (indexer.INDEX_DIR / "chunks.jsonl").read_bytes()
    assert "\u20b9 31,05,250.5 crore".encode("utf-8") in raw


def test_cli_build_info_and_errors(corpus, capsys):
    assert indexer.main(["info"]) == 1 and "No index yet" in capsys.readouterr().out
    assert indexer.main(["build", "--embedder", "stub", "--batch-size", "2"]) == 0
    out = capsys.readouterr().out
    assert f"{len(CORPUS)}/{len(CORPUS)} chunks (100%)" in out and "Index built" in out
    assert indexer.main(["info"]) == 0
    info = capsys.readouterr().out
    assert "model: stub" in info and DOC26 in info and DOC25 in info


def test_cli_build_without_chunked_documents_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert indexer.main(["build", "--embedder", "stub"]) == 1
    assert "chunker.py chunk" in capsys.readouterr().out
