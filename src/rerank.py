"""
rerank.py - re-order search results with a cross-encoder.

Hybrid search (dense + BM25 + RRF) is fast but only compares the question and a passage
indirectly. A cross-encoder reads the question and the passage TOGETHER and scores how well the
passage answers it. It is slower, so it only sees the top candidates (ask.py gives it about 20).

  * Runs locally (sentence-transformers), so it costs nothing on the spending cap.
  * Loaded on first use. If the package or model is missing, RerankerUnavailable is raised and
    ask.py carries on with the original search order.
  * The best result from the original ranking is always kept (protect_top), because a cross-encoder
    trained on ordinary text can underrate table pages whose value is in the exact numbers.

Install:  pip install sentence-transformers
Model:    RERANKER_MODEL in .env, default cross-encoder/ms-marco-MiniLM-L-6-v2 (small, fast on CPU).
          BAAI/bge-reranker-base is slower but often better; compare them on the golden set.
"""

from __future__ import annotations

import os

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankerUnavailable(RuntimeError):
    """The cross-encoder could not be loaded. The message says how to fix it."""


class Reranker:
    def __init__(self, model_name: str | None = None, max_chars: int = 1800, protect_top: int = 1, model=None):
        self.model_name = model_name or os.environ.get("RERANKER_MODEL", "").strip() or DEFAULT_RERANKER
        self.max_chars, self.protect_top = max_chars, protect_top
        self._model = model                      # tests can pass a fake with .predict(pairs)

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError:
                raise RerankerUnavailable("sentence-transformers is not installed. "
                                          "Run: pip install sentence-transformers") from None
            try:
                self._model = CrossEncoder(self.model_name, max_length=512)
            except Exception as exc:
                raise RerankerUnavailable(f"Could not load reranker {self.model_name!r}: "
                                          f"{type(exc).__name__}") from None
        return self._model

    def _passage(self, result) -> str:
        label = result.section or result.heading or ""
        return f"{label}\n{result.matched_text}"[: self.max_chars]

    def rerank(self, query: str, results: list, top_n: int) -> list[tuple[object, float]]:
        """The best top_n results as (result, score), best first."""
        if not results:
            return []
        scores = self._load().predict([(query, self._passage(r)) for r in results], show_progress_bar=False)
        scored = [(r, float(s)) for r, s in zip(results, scores)]
        ranked = sorted(enumerate(scored), key=lambda item: (-item[1][1], item[0]))
        chosen = [pair for _, pair in ranked[:top_n]]

        for original in scored[: self.protect_top]:           # keep the best of the original ranking
            if top_n > 1 and all(original[0] is not kept[0] for kept in chosen):
                chosen[-1] = original
        chosen.sort(key=lambda pair: -pair[1])
        return chosen