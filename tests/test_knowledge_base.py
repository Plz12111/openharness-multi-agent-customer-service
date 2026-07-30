"""Knowledge ingestion and production vector-store behavior tests."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from fastapi import UploadFile
from qdrant_client import QdrantClient
from starlette.datastructures import Headers

from memory.long_term import LongTermMemory
from memory.qdrant_store import QdrantKnowledgeStore
from services.document_ingestion import DocumentIngestionService, DocumentValidationError


class FakeSemanticEmbeddings:
    dimension = 4

    @staticmethod
    def _vector(text: str) -> list[float]:
        if "理财" in text or "收益" in text:
            return [1.0, 0.0, 0.0, 0.0]
        if "退款" in text:
            return [0.0, 1.0, 0.0, 0.0]
        return [0.0, 0.0, 1.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


@pytest.fixture
def knowledge_service(tmp_path: Path):
    store = LongTermMemory(
        index_path=str(tmp_path / "faiss_index"),
        chunk_size=40,
        chunk_overlap=8,
    )
    return DocumentIngestionService(store, max_file_size=1024)


class TestDocumentIngestion:
    @pytest.mark.asyncio
    async def test_upload_indexes_contextual_markdown_chunks(self, knowledge_service):
        upload = UploadFile(
            BytesIO(b"# Product\n\nAnnual return policy and risk notice."),
            filename="guide.md",
            headers=Headers({"content-type": "text/markdown"}),
        )

        result = await knowledge_service.ingest_upload(upload, "user-1")

        assert result.filename == "guide.md"
        assert result.chunk_count >= 1
        stored = knowledge_service.store._documents[0]
        assert stored["metadata"]["owner_id"] == "user-1"
        assert stored["metadata"]["section_title"] == "Product"
        assert stored["content"].startswith("文档: guide.md\n章节: Product")

    def test_duplicate_upload_is_idempotent(self, knowledge_service):
        first = knowledge_service.ingest_bytes(
            filename="policy.txt",
            data="退款政策内容".encode(),
            owner_id="user-1",
        )
        second = knowledge_service.ingest_bytes(
            filename="policy.txt",
            data="退款政策内容".encode(),
            owner_id="user-1",
        )

        assert second == first
        assert knowledge_service.store.document_count == first.chunk_count

    def test_same_file_is_isolated_between_owners(self, knowledge_service):
        data = "理财产品说明".encode()
        first = knowledge_service.ingest_bytes(
            filename="product.txt", data=data, owner_id="user-1"
        )
        second = knowledge_service.ingest_bytes(
            filename="product.txt", data=data, owner_id="user-2"
        )

        assert first.document_id != second.document_id
        user_one = knowledge_service.store.search(
            "理财产品", owner_ids=["user-1"], score_threshold=0.0
        )
        assert user_one
        assert all(item["metadata"]["owner_id"] == "user-1" for item in user_one)

    def test_list_and_delete_document(self, knowledge_service):
        result = knowledge_service.ingest_bytes(
            filename="policy.txt",
            data="退款政策内容".encode(),
            owner_id="user-1",
        )

        assert knowledge_service.store.list_documents("user-1")[0]["document_id"] == result.document_id
        assert knowledge_service.store.delete_document(result.document_id, "user-2") == 0
        assert knowledge_service.store.delete_document(result.document_id, "user-1") > 0
        assert knowledge_service.store.list_documents("user-1") == []

    def test_rejects_unsupported_and_oversized_files(self, knowledge_service):
        with pytest.raises(DocumentValidationError, match="不支持"):
            knowledge_service.ingest_bytes(
                filename="payload.exe", data=b"binary", owner_id="user-1"
            )
        with pytest.raises(DocumentValidationError, match="大小限制"):
            knowledge_service.ingest_bytes(
                filename="large.txt", data=b"x" * 1025, owner_id="user-1"
            )

    def test_sanitizes_client_path(self, knowledge_service):
        result = knowledge_service.ingest_bytes(
            filename="../../private/policy.txt",
            data="公开政策".encode(),
            owner_id="user-1",
        )
        assert result.filename == "policy.txt"


class TestQdrantKnowledgeStore:
    def test_tenant_search_and_delete(self):
        store = QdrantKnowledgeStore(
            embeddings=FakeSemanticEmbeddings(),
            embedding_dim=4,
            embedding_id="fake-v1",
            client=QdrantClient(":memory:"),
            create_payload_indexes=False,
            score_threshold=0.5,
        )
        store.add_documents_batch(
            [
                {
                    "content": "理财产品收益率",
                    "source": "a.md",
                    "metadata": {
                        "owner_id": "user-1",
                        "document_id": "doc-1",
                        "filename": "a.md",
                    },
                },
                {
                    "content": "理财产品内部政策",
                    "source": "b.md",
                    "metadata": {
                        "owner_id": "user-2",
                        "document_id": "doc-2",
                        "filename": "b.md",
                    },
                },
            ]
        )

        results = store.search("收益情况", owner_ids=["public", "user-1"])
        assert len(results) == 1
        assert results[0]["metadata"]["owner_id"] == "user-1"
        assert store.delete_document("doc-1", "user-2") == 0
        assert store.delete_document("doc-1", "user-1") == 1

    def test_rejects_dimension_mismatch(self):
        store = QdrantKnowledgeStore(
            embeddings=FakeSemanticEmbeddings(),
            embedding_dim=3,
            embedding_id="bad-dimension",
            client=QdrantClient(":memory:"),
            create_payload_indexes=False,
        )
        with pytest.raises(ValueError, match="dimension"):
            store.add_document("理财说明")
