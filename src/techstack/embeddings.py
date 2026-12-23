"""Passage splitting and embedding generation (separate from DeepSeek calls).

Two local embedding backends are available:

- ``hashing`` (default): a deterministic, dependency-free hashed
  bag-of-words/character n-gram embedder. It needs no model download and keeps
  search usable before a pretrained model is chosen.
- ``sentence-transformers``: a pretrained sentence embedding model (for
  example ``BAAI/bge-small-en-v1.5``, 384 dimensions, CPU-friendly). Install
  the optional ``embeddings`` extra first.

Embeddings are stored per description passage keyed by
``(description_hash, passage_index, embedding_model)`` in ``passage_embeddings``.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Protocol, Sequence

from sqlalchemy import delete, func, select
from sqlalchemy.orm import sessionmaker

from .models import JobPosting, PassageEmbedding

DEFAULT_BACKEND = "hashing"
DEFAULT_HASHING_MODEL = "local-hash-384-v1"
DEFAULT_SENTENCE_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_HASHING_DIM = 384
EMBEDDING_BACKEND_ENV = "TECHSTACK_EMBEDDING_BACKEND"
EMBEDDING_MODEL_ENV = "TECHSTACK_EMBEDDING_MODEL"
EMBED_BATCH_SIZE = 64

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9+#._-]*")
_PASSAGE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "for", "with", "in", "on", "to",
        "via", "using", "from", "by", "at", "as", "is", "are", "be", "we",
        "you", "your", "our", "this", "that", "will", "can", "have", "has",
        "who", "what", "which", "how", "do", "does", "it", "its", "they",
        "their", "them", "not", "but", "if", "into", "about", "than", "then",
        "also", "more", "most", "such", "all", "any", "each", "other",
    }
)


class EmbeddingError(RuntimeError):
    """Raised when an embedding backend cannot be loaded or used."""


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


def _normalize_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _WORD_RE.findall((text or "").lower()):
        token = raw.strip("._-").rstrip(".")
        if token and token not in _STOPWORDS:
            tokens.append(token)
    return tokens


def _hash_bucket(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    bucket = value % dim
    sign = 1.0 if (value >> 63) & 1 == 0 else -1.0
    return bucket, sign


class HashingEmbedder:
    """Deterministic hashed unigram/bigram/character n-gram embedder."""

    def __init__(self, dim: int = DEFAULT_HASHING_DIM) -> None:
        if dim <= 0:
            raise EmbeddingError("embedding dimension must be positive")
        self.dim = dim
        self.model_name = DEFAULT_HASHING_MODEL

    @staticmethod
    def _features(text: str) -> Counter[str]:
        tokens = _normalize_tokens(text)
        features: Counter[str] = Counter()
        for token in tokens:
            features[f"w:{token}"] += 1.0
            if len(token) >= 5:
                for index in range(len(token) - 3):
                    features[f"c:{token[index:index + 4]}"] += 0.25
        for left, right in zip(tokens, tokens[1:]):
            features[f"b:{left} {right}"] += 1.0
        return features

    def embed_text(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for feature, weight in self._features(text).items():
            bucket, sign = _hash_bucket(feature, self.dim)
            vector[bucket] += sign * weight
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_text(text) for text in texts]


class SentenceTransformerEmbedder:
    """Pretrained sentence-transformers backend (optional extra)."""

    def __init__(
        self,
        model_name: str = DEFAULT_SENTENCE_MODEL,
        *,
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise EmbeddingError(
                "sentence-transformers is not installed; install the optional "
                "extra with `uv pip install -e '.[embeddings]'` or use "
                "TECHSTACK_EMBEDDING_BACKEND=hashing"
            ) from exc
        self.model_name = model_name
        self._batch_size = batch_size
        self._model = SentenceTransformer(model_name, device=device)
        dimension = self._model.get_sentence_embedding_dimension()
        if not dimension:
            raise EmbeddingError(f"could not determine dimension for {model_name}")
        self.dim = int(dimension)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in vector] for vector in vectors]


def resolve_backend(backend: str | None = None) -> str:
    chosen = backend or os.environ.get(EMBEDDING_BACKEND_ENV) or DEFAULT_BACKEND
    if chosen not in ("hashing", "sentence-transformers"):
        raise EmbeddingError(
            f"unknown embedding backend {chosen!r}; use 'hashing' or "
            "'sentence-transformers'"
        )
    return chosen


def resolve_model_name(backend: str | None = None, model: str | None = None) -> str:
    chosen = resolve_backend(backend)
    explicit = model or os.environ.get(EMBEDDING_MODEL_ENV)
    if explicit:
        return explicit
    if chosen == "hashing":
        return DEFAULT_HASHING_MODEL
    return DEFAULT_SENTENCE_MODEL


def get_embedder(
    backend: str | None = None, model: str | None = None
) -> Embedder:
    chosen = resolve_backend(backend)
    model_name = resolve_model_name(chosen, model)
    if chosen == "hashing":
        if model_name != DEFAULT_HASHING_MODEL:
            raise EmbeddingError(
                f"hashing backend only provides {DEFAULT_HASHING_MODEL!r}, "
                f"not {model_name!r}; use the sentence-transformers backend"
            )
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model_name)


def split_passages(
    text: str, *, max_words: int = 120, overlap_words: int = 20
) -> list[str]:
    """Split description text into overlapping sentence-aligned passages."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    units = [
        unit.strip()
        for unit in _PASSAGE_SPLIT_RE.split(cleaned)
        if unit and unit.strip()
    ]
    expanded: list[str] = []
    for unit in units:
        words = unit.split()
        if len(words) <= max_words:
            expanded.append(unit)
            continue
        step = max(1, max_words - overlap_words)
        for start in range(0, len(words), step):
            expanded.append(" ".join(words[start:start + max_words]))
            if start + max_words >= len(words):
                break

    passages: list[str] = []
    current: list[str] = []
    current_words = 0
    for unit in expanded:
        unit_words = len(unit.split())
        if current and current_words + unit_words > max_words:
            passages.append(" ".join(current))
            tail: list[str] = []
            tail_words = 0
            for previous in reversed(current):
                previous_words = len(previous.split())
                if tail_words + previous_words > overlap_words:
                    break
                tail.insert(0, previous)
                tail_words += previous_words
            current = tail
            current_words = tail_words
        current.append(unit)
        current_words += unit_words
    if current:
        candidate = " ".join(current)
        if not passages or candidate != passages[-1]:
            passages.append(candidate)
    return passages


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


@dataclass
class EmbeddingRunSummary:
    model: str
    dim: int | None
    descriptions_considered: int
    already_indexed: int
    descriptions_pending: int
    descriptions_requested: int
    descriptions_embedded: int
    passages_stored: int
    skipped_empty: int
    dry_run: bool


def embed_pending_descriptions(
    session_factory: sessionmaker,
    *,
    embedder: Embedder | None = None,
    backend: str | None = None,
    model: str | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    clock: Callable[[], datetime] | None = None,
    batch_size: int = EMBED_BATCH_SIZE,
) -> EmbeddingRunSummary:
    """Compute and store passages/embeddings for descriptions not yet indexed."""
    if limit is not None and limit < 0:
        raise ValueError("limit must be zero or greater")
    if embedder is None and not dry_run:
        embedder = get_embedder(backend=backend, model=model)
    model_name = embedder.model_name if embedder is not None else resolve_model_name(backend, model)
    dim = embedder.dim if embedder is not None else (
        DEFAULT_HASHING_DIM if model_name == DEFAULT_HASHING_MODEL else None
    )

    with session_factory() as session:
        rows = session.execute(
            select(JobPosting.description_hash, func.min(JobPosting.description_text))
            .group_by(JobPosting.description_hash)
            .order_by(JobPosting.description_hash)
        ).all()
        indexed = set(
            session.scalars(
                select(PassageEmbedding.description_hash)
                .where(PassageEmbedding.embedding_model == model_name)
                .distinct()
            ).all()
        )

    considered = len(rows)
    skipped_empty = 0
    already_indexed = 0
    pending: list[tuple[str, str]] = []
    for description_hash, text in rows:
        if not (text or "").strip():
            skipped_empty += 1
            continue
        if description_hash in indexed:
            already_indexed += 1
            continue
        pending.append((description_hash, text))
    requested = pending[:limit] if limit is not None else pending
    summary = EmbeddingRunSummary(
        model=model_name,
        dim=dim,
        descriptions_considered=considered,
        already_indexed=already_indexed,
        descriptions_pending=len(pending),
        descriptions_requested=len(requested),
        descriptions_embedded=0,
        passages_stored=0,
        skipped_empty=skipped_empty,
        dry_run=dry_run,
    )
    if dry_run or not requested:
        return summary
    assert embedder is not None

    all_passages: list[tuple[str, int, str]] = []
    for description_hash, text in requested:
        for index, passage in enumerate(split_passages(text)):
            all_passages.append((description_hash, index, passage))
    if not all_passages:
        return summary

    texts = [passage for _, _, passage in all_passages]
    vectors: list[list[float]] = []
    for start in range(0, len(texts), max(1, batch_size)):
        vectors.extend(embedder.embed_texts(texts[start:start + max(1, batch_size)]))
    if len(vectors) != len(all_passages):
        raise EmbeddingError(
            f"embedder returned {len(vectors)} vectors for {len(all_passages)} passages"
        )
    for vector in vectors:
        if len(vector) != embedder.dim:
            raise EmbeddingError(
                f"embedder returned a vector of dimension {len(vector)}, "
                f"expected {embedder.dim}"
            )

    now = (clock or (lambda: datetime.now(timezone.utc)))()
    hashes = [description_hash for description_hash, _ in requested]
    with session_factory.begin() as session:
        session.execute(
            delete(PassageEmbedding).where(
                PassageEmbedding.embedding_model == model_name,
                PassageEmbedding.description_hash.in_(hashes),
            )
        )
        session.add_all(
            PassageEmbedding(
                description_hash=description_hash,
                passage_index=index,
                passage_text=passage,
                embedding_model=model_name,
                dim=embedder.dim,
                embedding=[float(value) for value in vector],
                embedded_at=now,
            )
            for (description_hash, index, passage), vector in zip(all_passages, vectors)
        )
    summary.descriptions_embedded = len(requested)
    summary.passages_stored = len(all_passages)
    return summary
