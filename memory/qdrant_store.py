"""Production knowledge-vector storage backed by Qdrant."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Sequence
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models

from memory.long_term import EmbeddingsProvider, LongTermMemory


class QdrantKnowledgeStore:
    """Qdrant implementation compatible with ``LongTermMemory`` retrieval APIs."""

    def __init__(
        self,
        *,
        embeddings: EmbeddingsProvider,
        embedding_dim: int,
        embedding_id: str,
        collection_name: str = "customer_service_knowledge",
        score_threshold: float = 0.40,
        chunk_size: int = 400,
        chunk_overlap: int = 60,
        url: str | None = None,
        api_key: str | None = None,
        timeout: float = 10.0,
        search_ef: int = 128,
        upsert_batch_size: int = 128,
        shard_number: int | None = None,
        replication_factor: int | None = None,
        write_consistency_factor: int | None = None,
        client: QdrantClient | None = None,
        create_payload_indexes: bool = True,
    ) -> None:
        self.embeddings = embeddings
        self.embedding_dim = embedding_dim
        self.embedding_id = embedding_id
        self.collection_name = collection_name
        self.score_threshold = score_threshold
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.search_ef = search_ef
        self.upsert_batch_size = upsert_batch_size
        self.client = client or QdrantClient(
            url=url or "http://localhost:6333",
            api_key=api_key,
            timeout=timeout,
        )
        self._ensure_collection(
            create_payload_indexes,
            shard_number,
            replication_factor,
            write_consistency_factor,
        )

    @property
    def document_count(self) -> int:
        return self.client.count(self.collection_name, exact=True).count

    def _ensure_collection(
        self,
        create_payload_indexes: bool,
        shard_number: int | None,
        replication_factor: int | None,
        write_consistency_factor: int | None,
    ) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.embedding_dim,
                    distance=models.Distance.COSINE,
                    on_disk=True,
                ),
                shard_number=shard_number,
                replication_factor=replication_factor,
                write_consistency_factor=write_consistency_factor,
                on_disk_payload=True,
                hnsw_config=models.HnswConfigDiff(
                    m=16,
                    ef_construct=128,
                    on_disk=True,
                ),
                metadata={
                    "embedding_id": self.embedding_id,
                    "embedding_dim": self.embedding_dim,
                },
            )
        else:
            collection = self.client.get_collection(self.collection_name)
            vectors = collection.config.params.vectors
            if not isinstance(vectors, models.VectorParams) or vectors.size != self.embedding_dim:
                raise ValueError(
                    f"Qdrant collection dimension does not match {self.embedding_dim}"
                )
            metadata = collection.config.metadata or {}
            stored_embedding_id = metadata.get("embedding_id")
            if stored_embedding_id != self.embedding_id:
                raise ValueError(
                    "Qdrant collection embedding model does not match current settings "
                    f"(stored={stored_embedding_id}, current={self.embedding_id})"
                )

        if create_payload_indexes:
            for field in ("owner_id", "document_id", "source"):
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )

    @staticmethod
    def _normalize(vector: Sequence[float]) -> list[float]:
        values = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(values))
        if norm:
            values = values / norm
        return values.tolist()

    @staticmethod
    def _chunk_id(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _point_id(document_id: str, chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{chunk_id}"))

    @staticmethod
    def _build_filter(
        *,
        owner_ids: Sequence[str] | None = None,
        owner_id: str | None = None,
        document_id: str | None = None,
    ) -> models.Filter | None:
        must: list[models.FieldCondition] = []
        if owner_ids:
            must.append(
                models.FieldCondition(
                    key="owner_id",
                    match=models.MatchAny(any=list(owner_ids)),
                )
            )
        elif owner_id:
            must.append(
                models.FieldCondition(
                    key="owner_id",
                    match=models.MatchValue(value=owner_id),
                )
            )
        if document_id:
            must.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            )
        return models.Filter(must=must) if must else None

    def add_document(
        self,
        content: str,
        source: str = "",
        metadata: dict | None = None,
    ) -> str:
        return self.add_documents_batch(
            [{"content": content, "source": source, "metadata": metadata or {}}]
        )[0]

    def add_documents_batch(self, documents: list[dict]) -> list[str]:
        prepared = []
        for item in documents:
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            metadata = item.get("metadata", {}) or {}
            chunk_id = self._chunk_id(content)
            document_id = str(metadata.get("document_id", chunk_id))
            prepared.append((chunk_id, document_id, content, item, metadata))
        if not prepared:
            return []

        vectors = self.embeddings.embed_documents([item[2] for item in prepared])
        if any(len(vector) != self.embedding_dim for vector in vectors):
            raise ValueError("Embedding provider returned an unexpected vector dimension")

        points = []
        ids = []
        for vector, (chunk_id, document_id, content, item, metadata) in zip(
            vectors, prepared
        ):
            ids.append(chunk_id)
            payload = {
                "id": chunk_id,
                "content": content,
                "source": str(item.get("source", "")),
                "metadata": metadata,
                "owner_id": str(metadata.get("owner_id", "public")),
                "document_id": document_id,
                "chunk_index": int(metadata.get("chunk_index", 0)),
            }
            points.append(
                models.PointStruct(
                    id=self._point_id(document_id, chunk_id),
                    vector=self._normalize(vector),
                    payload=payload,
                )
            )
        for start in range(0, len(points), self.upsert_batch_size):
            self.client.upsert(
                self.collection_name,
                points=points[start:start + self.upsert_batch_size],
                wait=True,
            )
        return ids

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float | None = None,
        owner_ids: Sequence[str] | None = None,
    ) -> list[dict]:
        if top_k <= 0 or not query.strip():
            return []
        threshold = self.score_threshold if score_threshold is None else score_threshold
        vector = self.embeddings.embed_query(query)
        if len(vector) != self.embedding_dim:
            raise ValueError("Embedding provider returned an unexpected vector dimension")
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=self._normalize(vector),
            query_filter=self._build_filter(owner_ids=owner_ids),
            search_params=models.SearchParams(hnsw_ef=self.search_ef, exact=False),
            limit=top_k,
            with_payload=True,
            score_threshold=threshold,
        )
        results = []
        for point in response.points:
            payload = dict(point.payload or {})
            results.append(
                {
                    "id": payload.get("id", str(point.id)),
                    "content": payload.get("content", ""),
                    "source": payload.get("source", ""),
                    "metadata": payload.get("metadata", {}),
                    "score": float(point.score),
                }
            )
        return results

    def list_documents(self, owner_id: str) -> list[dict[str, Any]]:
        grouped: dict[str, dict[str, Any]] = {}
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=self._build_filter(owner_id=owner_id),
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                payload = dict(record.payload or {})
                metadata = payload.get("metadata", {})
                document_id = str(payload.get("document_id", ""))
                summary = grouped.setdefault(
                    document_id,
                    {
                        "document_id": document_id,
                        "filename": metadata.get("filename", payload.get("source", "")),
                        "content_type": metadata.get("content_type", "text/plain"),
                        "size_bytes": metadata.get("size_bytes", 0),
                        "chunk_count": 0,
                        "uploaded_at": metadata.get("uploaded_at"),
                        "checksum": metadata.get("checksum"),
                    },
                )
                summary["chunk_count"] += 1
            if offset is None:
                break
        return sorted(
            grouped.values(),
            key=lambda item: item.get("uploaded_at") or "",
            reverse=True,
        )

    def delete_document(self, document_id: str, owner_id: str) -> int:
        query_filter = self._build_filter(owner_id=owner_id, document_id=document_id)
        count = self.client.count(
            self.collection_name,
            count_filter=query_filter,
            exact=True,
        ).count
        if count:
            self.client.delete(
                self.collection_name,
                points_selector=models.FilterSelector(filter=query_filter),
                wait=True,
            )
        return count

    def save(self) -> None:
        """Qdrant persists writes server-side; retained for store compatibility."""

    @classmethod
    def _chunk_text(cls, text: str, chunk_size: int, overlap: int) -> list[str]:
        return LongTermMemory._chunk_text(text, chunk_size, overlap)
