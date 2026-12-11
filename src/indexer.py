"""
indexer.py - build and load the search index (plain files, no database).

Files written to data/index/ :
    vectors.npy       one unit-length row per child chunk
    chunks.jsonl      the child chunk records, in the same order as the rows of vectors.npy
    index_meta.json   which model built it, vector size, chunk count, documents, build time

The index remembers the embedding model. Loading it with a different model raises
IndexMismatchError instead of silently comparing vectors from two models.

Usage (run from the project root, after chunker.py):
    python src/indexer.py build                    # index every chunked document
    python src/indexer.py build --embedder stub    # use the test stand-in (fast, not a real model)
    python src/indexer.py info
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from chunker import PROCESSED_DIR, _read_jsonl, _write_jsonl, load_children
from embed import get_embedder

INDEX_DIR = Path("data/index")
BATCH_SIZE = 64


class IndexMismatchError(RuntimeError):
    """The index was built with a different embedding model than the one in use."""


@dataclass
class Index:
    vectors: np.ndarray
    chunks: list[dict]
    meta: dict


def discover_doc_ids(processed_dir: Path = PROCESSED_DIR) -> list[str]:
    """Every document that has a chunks file."""
    return sorted(p.name[: -len(".children.jsonl")] for p in processed_dir.glob("*.children.jsonl"))


def build_index(
    doc_ids: list[str],
    embedder,
    processed_dir: Path = PROCESSED_DIR,
    index_dir: Path = INDEX_DIR,
    batch_size: int = BATCH_SIZE,
    progress=None,
) -> dict:
    """Embed every child chunk's embed_text and write the three index files. Returns the metadata."""
    chunks: list[dict] = []
    for doc_id in doc_ids:
        chunks.extend(load_children(doc_id, processed_dir))
    if not chunks:
        raise ValueError("No chunks to index. Run: python src/chunker.py chunk")

    texts = [c["embed_text"] for c in chunks]
    batches = []
    for start in range(0, len(texts), batch_size):
        batches.append(embedder.embed_documents(texts[start:start + batch_size]))
        if progress:
            progress(min(start + batch_size, len(texts)), len(texts))
    vectors = np.vstack(batches).astype(np.float32)

    meta = {
        "model": embedder.name,
        "dim": int(vectors.shape[1]),
        "count": int(vectors.shape[0]),
        "docs": list(doc_ids),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "vectors.npy", vectors)
    _write_jsonl(index_dir / "chunks.jsonl", chunks)
    (index_dir / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_index(embedder, index_dir: Path = INDEX_DIR) -> Index:
    """Load the index, refusing if it was built by a different model or is inconsistent."""
    meta_path = index_dir / "index_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No index at {index_dir}. Run: python src/indexer.py build")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["model"] != embedder.name or meta["dim"] != getattr(embedder, "dim", meta["dim"]):
        raise IndexMismatchError(
            f"The index was built with model {meta['model']!r} ({meta['dim']} dimensions) but you are "
            f"searching with {embedder.name!r}. Rebuild with: python src/indexer.py build --embedder {embedder.name}"
        )
    vectors = np.load(index_dir / "vectors.npy")
    chunks = _read_jsonl(index_dir / "chunks.jsonl")
    if len(chunks) != vectors.shape[0] or vectors.shape[0] != meta["count"]:
        raise IndexMismatchError(
            f"The index files disagree ({vectors.shape[0]} vectors, {len(chunks)} chunks, "
            f"{meta['count']} recorded). Rebuild with: python src/indexer.py build"
        )
    return Index(vectors=vectors, chunks=chunks, meta=meta)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cmd_build(args: argparse.Namespace) -> int:
    doc_ids = args.doc_ids or discover_doc_ids()
    if not doc_ids:
        print("No chunked documents found. Run: python src/chunker.py chunk")
        return 1
    embedder = get_embedder(args.embedder)
    print(f"Embedding with {embedder.name} ({embedder.dim} dimensions) for {len(doc_ids)} document(s)...")
    last = {"pct": -1}

    def progress(done: int, total: int) -> None:
        pct = int(100 * done / total)
        if pct // 10 != last["pct"] // 10 or done == total:
            print(f"  {done}/{total} chunks ({pct}%)")
        last["pct"] = pct

    meta = build_index(doc_ids, embedder, batch_size=args.batch_size, progress=progress)
    print(f"Index built: {meta['count']} chunks, {meta['dim']} dimensions -> {INDEX_DIR}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    meta_path = INDEX_DIR / "index_meta.json"
    if not meta_path.exists():
        print("No index yet. Run: python src/indexer.py build")
        return 1
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    print(f"model: {meta['model']}  dimensions: {meta['dim']}  chunks: {meta['count']}  built: {meta['built_at']}")
    print("documents: " + ", ".join(meta["docs"]))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build and inspect the search index")
    sub = p.add_subparsers(dest="command", required=True)
    sb = sub.add_parser("build", help="embed all chunks and write the index")
    sb.add_argument("doc_ids", nargs="*")
    sb.add_argument("--embedder", help="model name, or 'stub' for the test stand-in")
    sb.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    sb.set_defaults(func=cmd_build)
    si = sub.add_parser("info", help="show what the index was built with")
    si.set_defaults(func=cmd_info)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
