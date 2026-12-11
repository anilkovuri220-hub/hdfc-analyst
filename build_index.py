"""
build_index.py - build and persist vector/metadata index artifacts from child chunks.

Refuses to run if an existing index was built with a different embedding model
name, unless --force is explicitly passed.

Usage (run from the project root, after parse.py and chunker.py):
    python src/build_index.py build
    python src/build_index.py build HDFCBANK_FY2026_annual_report
    python src/build_index.py build --embedder stub:64 --force
    python src/build_index.py info
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from chunker import PROCESSED_DIR, load_children, read_registry
from embed import DEFAULT_SPEC, get_embedder, validate_vectors

INDEX_DIR = Path("data/index")
EMBEDDINGS_FILE = "child_embeddings.npy"
CHUNKS_FILE = "child_chunks.jsonl"
META_FILE = "index_meta.json"


class ModelMismatchError(RuntimeError):
    """Raised when attempting to build/update an index with a different model name."""


def load_index_meta(index_dir: Path = INDEX_DIR) -> dict | None:
    meta_path = index_dir / META_FILE
    if not meta_path.exists():
        return None
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)


def check_model_compatibility(
    existing_meta: dict | None,
    embedder_name: str,
    force: bool = False,
) -> None:
    """Refuse to run if an existing index uses a different model name."""
    if not existing_meta or force:
        return
    prior_model = existing_meta.get("model_name") or (existing_meta.get("embedder") or {}).get("name")
    if prior_model and prior_model != embedder_name:
        raise ModelMismatchError(
            f"Index model mismatch: existing index uses {prior_model!r}, "
            f"but requested model is {embedder_name!r}. "
            f"Refusing to run without --force."
        )


def collect_children(
    doc_ids: list[str] | None = None,
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[list[str], list[dict]]:
    targets = doc_ids or sorted(read_registry())
    if not targets:
        targets = sorted(p.stem.replace(".children", "") for p in processed_dir.glob("*.children.jsonl"))
    all_children: list[dict] = []
    used_docs: list[str] = []
    for doc_id in targets:
        rows = load_children(doc_id, processed_dir=processed_dir)
        all_children.extend(rows)
        used_docs.append(doc_id)
    return used_docs, all_children


def build_index(
    doc_ids: list[str] | None = None,
    embedder_spec: str = DEFAULT_SPEC,
    processed_dir: Path = PROCESSED_DIR,
    index_dir: Path = INDEX_DIR,
    force: bool = False,
) -> dict:
    embedder = get_embedder(embedder_spec)
    existing_meta = load_index_meta(index_dir)
    check_model_compatibility(existing_meta, embedder.name, force=force)

    docs, children = collect_children(doc_ids=doc_ids, processed_dir=processed_dir)
    texts = [row.get("embed_text") or row["text"] for row in children]

    started = time.perf_counter()
    vectors = embedder.embed_documents(texts)
    elapsed = time.perf_counter() - started
    validate_vectors(vectors, embedder.dim, allow_zero=True)

    index_dir.mkdir(parents=True, exist_ok=True)
    emb_path = index_dir / EMBEDDINGS_FILE
    chunks_path = index_dir / CHUNKS_FILE
    meta_path = index_dir / META_FILE

    np.save(emb_path, np.asarray(vectors, dtype=np.float32))
    with open(chunks_path, "w", encoding="utf-8") as f:
        for idx, row in enumerate(children):
            record = {
                "row_idx": idx,
                "chunk_id": row["chunk_id"],
                "parent_id": row["parent_id"],
                "doc_id": row["doc_id"],
                "company": row.get("company"),
                "fiscal_year": row.get("fiscal_year"),
                "doc_type": row.get("doc_type"),
                "pdf_page": row.get("pdf_page"),
                "printed_page": row.get("printed_page"),
                "section": row.get("section", ""),
                "heading": row.get("heading", ""),
                "chunk_type": row.get("chunk_type", "text"),
                "text": row["text"],
                "embed_text": row.get("embed_text", row["text"]),
                "n_chars": row.get("n_chars", len(row["text"])),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    meta = {
        "model_name": embedder.name,
        "dim": embedder.dim,
        "embedder": embedder.identity(),
        "docs": docs,
        "n_chunks": len(children),
        "embed_seconds": round(elapsed, 3),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def _print_utf8(text: str) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print(text)


def cmd_build(args: argparse.Namespace) -> int:
    try:
        meta = build_index(
            doc_ids=args.doc_ids or None,
            embedder_spec=args.embedder,
            force=args.force,
        )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        _print_utf8(f"ERROR: {exc}")
        return 1
    _print_utf8(
        f"Built index: {meta['n_chunks']} chunks, dim={meta['dim']}, "
        f"model={meta['model_name']!r}, time={meta['embed_seconds']}s"
    )
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    meta = load_index_meta(Path(args.index_dir))
    if meta is None:
        _print_utf8(f"No index metadata found in {args.index_dir}")
        return 1
    _print_utf8(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build vector index over child chunks")
    sub = p.add_subparsers(dest="command", required=True)

    sb = sub.add_parser("build", help="embed child chunks and write index files")
    sb.add_argument("doc_ids", nargs="*")
    sb.add_argument("--embedder", default=DEFAULT_SPEC)
    sb.add_argument("--force", action="store_true", help="allow rebuilding when model name changes")
    sb.set_defaults(func=cmd_build)

    si = sub.add_parser("info", help="show metadata of the current index")
    si.add_argument("--index-dir", default=str(INDEX_DIR))
    si.set_defaults(func=cmd_info)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())