"""TF-IDF, BM25, and FAISS retrieval. Embeddings can be cached.

The hashing embedder is a deterministic stand-in for tests and the CPU
development run. It is not Qwen3-Embedding-0.6B.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from care_trace.evidence.corpus import Passage


@dataclass(frozen=True)
class Hit:
    passage_id: str
    score: float
    rank: int


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return float("nan")
    return float(len(set(retrieved[:k]) & relevant) > 0)


def mean_reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    if not relevant:
        return float("nan")
    for rank, passage_id in enumerate(retrieved, start=1):
        if passage_id in relevant:
            return 1.0 / rank
    return 0.0


def _tokens(text: str) -> list[str]:
    return [tok for tok in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split() if tok]


def identifier_bonus(query: str, passage_text: str) -> float:
    """Boost a passage that actually names the candidate variable.

    The question, treatment, and outcome words are shared by many passages.
    The candidate identifier is the part that should distinguish them.
    """
    marker = "Candidate variable: "
    if marker not in query:
        return 0.0
    variable = query.split(marker, 1)[1].split(".", 1)[0].strip()
    if variable and variable in passage_text:
        return 10.0
    return 0.0


class TfidfRetriever:
    def __init__(self, passages: list[Passage]) -> None:
        self.passages = list(passages)
        self._ids = [passage.passage_id for passage in self.passages]
        self._vectorizer = TfidfVectorizer()
        self._matrix = self._vectorizer.fit_transform(passage.text for passage in self.passages)

    def query(self, text: str, k: int, bonus: bool = True) -> list[Hit]:
        scores = (self._matrix @ self._vectorizer.transform([text]).T).toarray().ravel()
        if bonus:
            for index, passage in enumerate(self.passages):
                scores[index] += identifier_bonus(text, passage.text)
        return _top_hits(self._ids, scores, k)


class Bm25Retriever:
    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75) -> None:
        self.passages = list(passages)
        self._ids = [passage.passage_id for passage in self.passages]
        self._k1 = k1
        self._b = b
        docs = [_tokens(passage.text) for passage in self.passages]
        self._docs = docs
        self._avg = float(np.mean([len(doc) for doc in docs])) if docs else 0.0
        df: dict[str, int] = {}
        for doc in docs:
            for token in set(doc):
                df[token] = df.get(token, 0) + 1
        self._df = df
        self._n = len(docs)

    def query(self, text: str, k: int, bonus: bool = True) -> list[Hit]:
        query_tokens = _tokens(text)
        scores = np.zeros(self._n, dtype=float)
        for index, doc in enumerate(self._docs):
            if not doc:
                continue
            counts: dict[str, int] = {}
            for token in doc:
                counts[token] = counts.get(token, 0) + 1
            length_norm = 1.0 - self._b + self._b * (len(doc) / self._avg if self._avg else 1.0)
            total = 0.0
            for token in query_tokens:
                freq = counts.get(token, 0)
                if freq == 0 or token not in self._df:
                    continue
                idf = np.log(1.0 + (self._n - self._df[token] + 0.5) / (self._df[token] + 0.5))
                total += idf * (freq * (self._k1 + 1.0)) / (freq + self._k1 * length_norm)
            extra = identifier_bonus(text, self.passages[index].text) if bonus else 0.0
            scores[index] = total + extra
        return _top_hits(self._ids, scores, k)


def hashing_embed(texts: list[str], dim: int = 64) -> np.ndarray:
    vectors = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in _tokens(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vectors[row, bucket] += sign
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    return vectors / norms


def cached_embeddings(path: Path, texts: list[str], vectors: np.ndarray) -> np.ndarray:
    """Store vectors next to a hash of the text. A changed corpus is recomputed."""
    key = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    key_path = path.with_suffix(".key")
    if path.exists() and key_path.exists() and key_path.read_text(encoding="utf-8") == key:
        return np.load(path)["vectors"]
    np.savez_compressed(path, vectors=vectors)
    key_path.write_text(key, encoding="utf-8")
    return vectors


class FaissRetriever:
    def __init__(self, passages: list[Passage], vectors: np.ndarray) -> None:
        if len(passages) != len(vectors):
            raise ValueError("one vector is required per passage")
        self.passages = list(passages)
        self._ids = [passage.passage_id for passage in self.passages]
        self._vectors = np.asarray(vectors, dtype=np.float32)
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("faiss is required for FaissRetriever") from exc
        index = faiss.IndexFlatIP(self._vectors.shape[1])
        index.add(self._vectors)
        self._index = index

    def query_vector(self, vector: np.ndarray, k: int) -> list[Hit]:
        return self.query(vector, "", k, bonus=False)

    def query(self, vector: np.ndarray, text: str, k: int, bonus: bool = True) -> list[Hit]:
        query = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        scores, indices = self._index.search(query, len(self._ids))
        by_id = {passage.passage_id: passage for passage in self.passages}
        adjusted: list[tuple[str, float]] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            passage_id = self._ids[int(index)]
            extra = identifier_bonus(text, by_id[passage_id].text) if bonus else 0.0
            adjusted.append((passage_id, float(score) + extra))
        adjusted.sort(key=lambda item: -item[1])
        return [Hit(passage_id, score, rank) for rank, (passage_id, score) in enumerate(adjusted[:k], start=1)]


def _top_hits(ids: list[str], scores: np.ndarray, k: int) -> list[Hit]:
    if k < 1:
        raise ValueError("k must be at least 1")
    order = np.argsort(-scores)[: min(k, len(ids))]
    return [Hit(ids[int(index)], float(scores[int(index)]), rank) for rank, index in enumerate(order, start=1)]


class QwenEmbedding:
    """Lazy loader for Qwen/Qwen3-Embedding-0.6B. Import happens on first use."""

    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-0.6B", device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model = None

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)


def query_text(variable: str) -> str:
    from care_trace.evidence.graphs import OUTCOME, QUESTION, TREATMENT

    return (
        f"{variable}. {variable}. {variable}. "
        f"Question: {QUESTION} Treatment: {TREATMENT}. Outcome: {OUTCOME}. "
        f"Candidate variable: {variable}. "
        "Measurement timing: does the passage place the variable before treatment?"
    )


def relevant_ids(passages: list[Passage], variable: str) -> set[str]:
    return {
        passage.passage_id
        for passage in passages
        if passage.variable == variable and passage.passage_id.endswith(":relevant")
    }
