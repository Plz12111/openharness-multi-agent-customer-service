"""Persistent knowledge storage backed by embeddings and FAISS."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

try:
    import tiktoken
except ImportError:
    tiktoken = None


class EmbeddingsProvider(Protocol):
    """The subset of the LangChain embeddings interface used here."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class LongTermMemory:
    """Knowledge chunks with configurable embeddings and exact FAISS retrieval.

    When ``embeddings`` is omitted, a deterministic local feature-hashing model
    is used. It keeps tests and offline development functional; production
    should inject a production semantic embedding provider.
    """

    SUPPORTED_EXTENSIONS = {".txt", ".md"}

    def __init__(
        self,
        index_path: str = "./vector_store/faiss_index",
        embedding_dim: int = 1536,
        embeddings: EmbeddingsProvider | None = None,
        embedding_id: str = "local-feature-hashing-v1",
        score_threshold: float = 0.25,
        chunk_size: int = 400,
        chunk_overlap: int = 60,
    ):
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if not -1.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold must be between -1 and 1")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

        self.index_path = Path(index_path)
        self.embedding_dim = embedding_dim
        self.embeddings = embeddings
        self.embedding_id = embedding_id
        self.score_threshold = score_threshold
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._documents: list[dict[str, Any]] = []
        self._document_ids: set[str] = set()
        self._index = None
        self._faiss_enabled = faiss is not None
        self._lock = threading.RLock()
        self._init_index()

    @property
    def metadata_path(self) -> Path:
        return self.index_path.with_suffix(".meta.json")

    @property
    def document_count(self) -> int:
        with self._lock:
            return len(self._documents)

    @property
    def manifest_path(self) -> Path:
        return self.index_path.with_suffix(".config.json")

    def _init_index(self) -> None:
        """Load an index only when its embedding configuration is compatible."""
        if not self._faiss_enabled:
            return

        if not self.index_path.exists():
            self._index = faiss.IndexFlatIP(self.embedding_dim)
            return

        if self.embeddings is not None and not self.manifest_path.exists():
            raise ValueError(
                f"Legacy FAISS index {self.index_path} has no embedding manifest; "
                "rebuild it before enabling semantic embeddings"
            )

        if self.manifest_path.exists():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            stored_id = manifest.get("embedding_id")
            stored_dim = int(manifest.get("embedding_dim", 0))
            if stored_id != self.embedding_id or stored_dim != self.embedding_dim:
                raise ValueError(
                    "FAISS index embedding configuration does not match the current "
                    f"settings (stored={stored_id}/{stored_dim}, "
                    f"current={self.embedding_id}/{self.embedding_dim})"
                )

        index = faiss.read_index(str(self.index_path))
        if index.d != self.embedding_dim:
            raise ValueError(
                f"FAISS index dimension {index.d} does not match {self.embedding_dim}"
            )

        documents: list[dict[str, Any]] = []
        if self.metadata_path.exists():
            documents = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if index.ntotal != len(documents):
            raise ValueError(
                "FAISS index and document metadata are inconsistent: "
                f"{index.ntotal} vectors != {len(documents)} documents"
            )

        self._index = index
        self._documents = documents
        self._document_ids = {str(doc["id"]) for doc in documents}

    @staticmethod
    def _normalize_text(text: str) -> str:
        normalized = text.lower()
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized.strip()

    def _extract_embedding_features(self, text: str) -> dict[str, float]:
        """Extract deterministic lexical features for the offline fallback."""
        normalized = self._normalize_text(text)
        features: dict[str, float] = {}

        def add_feature(name: str, weight: float = 1.0) -> None:
            if name:
                features[name] = features.get(name, 0.0) + weight

        for token in re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)?", normalized):
            add_feature(f"word:{token}")
        for number in re.findall(r"\d+(?:\.\d+)?%?", normalized):
            add_feature(f"number:{number}", 1.4)

        chinese_chars = re.findall(r"[\u4e00-\u9fff]", normalized)
        for char in chinese_chars:
            add_feature(f"zh_char:{char}", 0.25)
        for n, weight in ((2, 1.0), (3, 1.35)):
            for i in range(len(chinese_chars) - n + 1):
                add_feature(f"zh_{n}gram:{''.join(chinese_chars[i:i + n])}", weight)
        return features

    def _feature_to_index_and_sign(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        return value % self.embedding_dim, 1.0 if (value >> 63) == 0 else -1.0

    def _embed_text(self, text: str) -> np.ndarray:
        """Create one normalized local fallback vector."""
        vec = np.zeros(self.embedding_dim, dtype=np.float32)
        for feature, weight in self._extract_embedding_features(text).items():
            index, sign = self._feature_to_index_and_sign(feature)
            vec[index] += sign * math.sqrt(weight)
        return self._normalize_vector(vec)

    @staticmethod
    def _normalize_vector(vector: Sequence[float] | np.ndarray) -> np.ndarray:
        vec = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec if norm == 0.0 else vec / norm

    def _embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        if self.embeddings is None:
            vectors = [self._embed_text(text) for text in texts]
        else:
            vectors = [
                self._normalize_vector(vector)
                for vector in self.embeddings.embed_documents(texts)
            ]
        matrix = np.asarray(vectors, dtype=np.float32)
        self._validate_embedding_matrix(matrix)
        return matrix

    def _embed_query(self, text: str) -> np.ndarray:
        vector = (
            self._embed_text(text)
            if self.embeddings is None
            else self._normalize_vector(self.embeddings.embed_query(text))
        )
        if vector.shape != (self.embedding_dim,):
            raise ValueError(
                f"Embedding provider returned dimension {vector.size}; "
                f"expected {self.embedding_dim}"
            )
        return vector

    def _validate_embedding_matrix(self, matrix: np.ndarray) -> None:
        if matrix.ndim != 2 or matrix.shape[1] != self.embedding_dim:
            actual = matrix.shape[1] if matrix.ndim == 2 else matrix.shape
            raise ValueError(
                f"Embedding provider returned dimension {actual}; "
                f"expected {self.embedding_dim}"
            )

    @staticmethod
    def _document_id(
        content: str,
        source: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        del source
        metadata = metadata or {}
        identity = "\0".join(
            (
                str(metadata.get("owner_id", "")),
                str(metadata.get("document_id", "")),
                content,
            )
        )
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]

    def add_document(
        self,
        content: str,
        source: str = "",
        metadata: dict | None = None,
    ) -> str:
        """Add one document, skipping an exact duplicate already in the store."""
        doc_id = self._document_id(content, source, metadata)
        self.add_documents_batch(
            [{"content": content, "source": source, "metadata": metadata or {}}]
        )
        return doc_id

    def add_documents_batch(self, documents: list[dict]) -> list[str]:
        """Embed and add a batch in one provider request."""
        with self._lock:
            pending: list[dict[str, Any]] = []
            returned_ids: list[str] = []
            pending_ids: set[str] = set()

            for item in documents:
                content = str(item.get("content", "")).strip()
                source = str(item.get("source", ""))
                metadata = item.get("metadata", {}) or {}
                doc_id = self._document_id(content, source, metadata)
                returned_ids.append(doc_id)
                if not content or doc_id in self._document_ids or doc_id in pending_ids:
                    continue
                pending_ids.add(doc_id)
                pending.append(
                    {
                        "id": doc_id,
                        "content": content,
                        "source": source,
                        "metadata": metadata,
                    }
                )

            if not pending:
                return returned_ids

            vectors = self._embed_documents([doc["content"] for doc in pending])
            if self._index is not None:
                self._index.add(vectors)
            self._documents.extend(pending)
            self._document_ids.update(doc["id"] for doc in pending)
            return returned_ids

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float | None = None,
        owner_ids: Sequence[str] | None = None,
    ) -> list[dict]:
        """Return at most ``top_k`` chunks whose cosine score meets the threshold."""
        with self._lock:
            if top_k <= 0 or not query.strip() or not self._documents:
                return []
            threshold = self.score_threshold if score_threshold is None else score_threshold
            if not -1.0 <= threshold <= 1.0:
                raise ValueError("score_threshold must be between -1 and 1")
            if self._index is None:
                return self._fallback_search(query, top_k, threshold, owner_ids)

            query_vec = self._embed_query(query).reshape(1, -1)
            candidate_limit = len(self._documents) if owner_ids else min(
                top_k, len(self._documents)
            )
            scores, indices = self._index.search(query_vec, candidate_limit)
            allowed_owners = set(owner_ids or [])
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._documents) or float(score) < threshold:
                    continue
                doc = self._documents[idx]
                owner_id = str(doc.get("metadata", {}).get("owner_id", "public"))
                if allowed_owners and owner_id not in allowed_owners:
                    continue
                result = doc.copy()
                result["score"] = float(score)
                results.append(result)
                if len(results) >= top_k:
                    break
            return results

    def _fallback_search(
        self,
        query: str,
        top_k: int,
        score_threshold: float = 0.0,
        owner_ids: Sequence[str] | None = None,
    ) -> list[dict]:
        """Keyword fallback used only when FAISS is unavailable."""
        normalized = self._normalize_text(query)
        query_terms = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{2,}", normalized))
        if not query_terms:
            return []

        allowed_owners = set(owner_ids or [])
        scored: list[tuple[float, dict]] = []
        for doc in self._documents:
            owner_id = str(doc.get("metadata", {}).get("owner_id", "public"))
            if allowed_owners and owner_id not in allowed_owners:
                continue
            content = self._normalize_text(doc["content"])
            score = sum(term in content for term in query_terms) / len(query_terms)
            if score >= score_threshold and score > 0:
                result = doc.copy()
                result["score"] = float(score)
                scored.append((score, result))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]

    def save(self) -> None:
        """Persist vectors, documents and the embedding compatibility manifest."""
        with self._lock:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            index_tmp = self.index_path.with_name(f"{self.index_path.name}.tmp")
            metadata_tmp = self.metadata_path.with_name(f"{self.metadata_path.name}.tmp")
            manifest_tmp = self.manifest_path.with_name(f"{self.manifest_path.name}.tmp")
            if self._index is not None:
                faiss.write_index(self._index, str(index_tmp))
            metadata_tmp.write_text(
                json.dumps(self._documents, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            manifest_tmp.write_text(
                json.dumps(
                    {
                        "embedding_id": self.embedding_id,
                        "embedding_dim": self.embedding_dim,
                        "normalized": True,
                        "distance": "cosine_via_inner_product",
                        "chunk_size": self.chunk_size,
                        "chunk_overlap": self.chunk_overlap,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            if self._index is not None:
                os.replace(index_tmp, self.index_path)
            os.replace(metadata_tmp, self.metadata_path)
            os.replace(manifest_tmp, self.manifest_path)

    def list_documents(self, owner_id: str) -> list[dict[str, Any]]:
        """Return one summary row per uploaded document owned by ``owner_id``."""
        with self._lock:
            grouped: dict[str, dict[str, Any]] = {}
            for chunk in self._documents:
                metadata = chunk.get("metadata", {})
                if metadata.get("owner_id", "public") != owner_id:
                    continue
                document_id = str(metadata.get("document_id", chunk["id"]))
                summary = grouped.setdefault(
                    document_id,
                    {
                        "document_id": document_id,
                        "filename": metadata.get("filename", chunk.get("source", "")),
                        "content_type": metadata.get("content_type", "text/plain"),
                        "size_bytes": metadata.get("size_bytes", 0),
                        "chunk_count": 0,
                        "uploaded_at": metadata.get("uploaded_at"),
                        "checksum": metadata.get("checksum"),
                    },
                )
                summary["chunk_count"] += 1
            return sorted(
                grouped.values(),
                key=lambda item: item.get("uploaded_at") or "",
                reverse=True,
            )

    def delete_document(self, document_id: str, owner_id: str) -> int:
        """Delete one owner's document and rebuild the local exact index."""
        with self._lock:
            kept = []
            deleted = 0
            for chunk in self._documents:
                metadata = chunk.get("metadata", {})
                matches = (
                    str(metadata.get("document_id", "")) == document_id
                    and str(metadata.get("owner_id", "public")) == owner_id
                )
                if matches:
                    deleted += 1
                else:
                    kept.append(chunk)
            if not deleted:
                return 0

            vectors = self._embed_documents([doc["content"] for doc in kept])
            self._index = (
                faiss.IndexFlatIP(self.embedding_dim) if self._faiss_enabled else None
            )
            if self._index is not None and len(vectors):
                self._index.add(vectors)
            self._documents = kept
            self._document_ids = {str(doc["id"]) for doc in kept}
            self.save()
            return deleted

    def load_knowledge_base(self, kb_dir: str) -> int:
        """Load and chunk all supported text documents from a directory."""
        kb_path = Path(kb_dir)
        if not kb_path.exists():
            return 0

        batch: list[dict[str, Any]] = []
        for file_path in sorted(path for path in kb_path.rglob("*") if path.is_file()):
            if file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                continue
            content = file_path.read_text(encoding="utf-8")
            chunks = self._chunk_text(content, self.chunk_size, self.chunk_overlap)
            relative_source = str(file_path.relative_to(kb_path))
            for index, chunk in enumerate(chunks):
                batch.append(
                    {
                        "content": chunk,
                        "source": relative_source,
                        "metadata": {
                            "file": str(file_path),
                            "owner_id": "public",
                            "document_id": hashlib.sha256(
                                relative_source.encode("utf-8")
                            ).hexdigest()[:24],
                            "filename": file_path.name,
                            "content_type": "text/markdown"
                            if file_path.suffix.lower() == ".md"
                            else "text/plain",
                            "chunk_index": index,
                            "chunk_count": len(chunks),
                        },
                    }
                )
        before = len(self._documents)
        self.add_documents_batch(batch)
        return len(self._documents) - before

    @staticmethod
    @lru_cache(maxsize=1)
    def _token_encoder():
        return tiktoken.get_encoding("cl100k_base") if tiktoken is not None else None

    @classmethod
    def _encode(cls, text: str) -> list[int] | list[str]:
        encoder = cls._token_encoder()
        return encoder.encode(text, disallowed_special=()) if encoder else list(text)

    @classmethod
    def _decode(cls, tokens: Sequence[int] | Sequence[str]) -> str:
        encoder = cls._token_encoder()
        return encoder.decode(list(tokens)) if encoder else "".join(tokens)

    @classmethod
    def _chunk_text(
        cls,
        text: str,
        chunk_size: int = 400,
        overlap: int = 60,
    ) -> list[str]:
        """Split on paragraph/sentence boundaries with a true token budget."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than chunk_size")
        normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not normalized:
            return []

        units = re.findall(
            r".+?(?:\n{2,}|(?<=[。！？!?；;])|$)",
            normalized,
            flags=re.DOTALL,
        )
        chunks: list[str] = []
        current: list[int] | list[str] = []

        def flush() -> None:
            nonlocal current
            decoded = cls._decode(current).strip()
            if decoded and (not chunks or decoded != chunks[-1]):
                chunks.append(decoded)
            current = list(current[-overlap:]) if overlap else []

        for unit in units:
            remaining = list(cls._encode(unit))
            while remaining:
                capacity = chunk_size - len(current)
                if capacity == 0:
                    flush()
                    capacity = chunk_size - len(current)
                if len(remaining) <= capacity:
                    current.extend(remaining)
                    remaining = []
                else:
                    current.extend(remaining[:capacity])
                    remaining = remaining[capacity:]
                    flush()
        if current:
            decoded = cls._decode(current).strip()
            if decoded and (not chunks or decoded != chunks[-1]):
                chunks.append(decoded)
        return chunks
