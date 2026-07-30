"""Validated document extraction, contextual chunking and vector indexing."""

from __future__ import annotations

import asyncio
import hashlib
import re
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Protocol

from docx import Document
from fastapi import UploadFile
from pypdf import PdfReader


class KnowledgeStore(Protocol):
    chunk_size: int
    chunk_overlap: int

    def add_documents_batch(self, documents: list[dict]) -> list[str]: ...

    def save(self) -> None: ...

    def list_documents(self, owner_id: str) -> list[dict[str, Any]]: ...

    @classmethod
    def _chunk_text(cls, text: str, chunk_size: int, overlap: int) -> list[str]: ...


class DocumentValidationError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class DocumentSection:
    text: str
    title: str | None = None
    page: int | None = None


@dataclass(frozen=True)
class IngestedDocument:
    document_id: str
    filename: str
    content_type: str
    size_bytes: int
    chunk_count: int
    uploaded_at: str
    checksum: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DocumentIngestionService:
    """Turn supported user files into traceable, tenant-scoped vector chunks."""

    CONTENT_TYPES = {
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }

    def __init__(
        self,
        store: KnowledgeStore,
        max_file_size: int = 20 * 1024 * 1024,
        max_extracted_characters: int = 5_000_000,
        max_pages: int = 500,
        max_chunks: int = 10_000,
    ):
        self.store = store
        self.max_file_size = max_file_size
        self.max_extracted_characters = max_extracted_characters
        self.max_pages = max_pages
        self.max_chunks = max_chunks

    async def ingest_upload(self, upload: UploadFile, owner_id: str) -> IngestedDocument:
        data = await self._read_limited(upload)
        return await asyncio.to_thread(
            self.ingest_bytes,
            filename=upload.filename or "",
            data=data,
            owner_id=owner_id,
            declared_content_type=upload.content_type,
        )

    async def _read_limited(self, upload: UploadFile) -> bytes:
        chunks = []
        total = 0
        while block := await upload.read(1024 * 1024):
            total += len(block)
            if total > self.max_file_size:
                raise DocumentValidationError(
                    f"文件超过 {self.max_file_size // (1024 * 1024)} MB 限制",
                    status_code=413,
                )
            chunks.append(block)
        return b"".join(chunks)

    def ingest_bytes(
        self,
        *,
        filename: str,
        data: bytes,
        owner_id: str,
        declared_content_type: str | None = None,
    ) -> IngestedDocument:
        safe_name = self._safe_filename(filename)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in self.CONTENT_TYPES:
            supported = ", ".join(sorted(self.CONTENT_TYPES))
            raise DocumentValidationError(f"不支持的文件类型，可上传: {supported}")
        if not data:
            raise DocumentValidationError("不能上传空文件")
        if len(data) > self.max_file_size:
            raise DocumentValidationError("文件超过大小限制", status_code=413)
        if not owner_id.strip() or len(owner_id) > 128:
            raise DocumentValidationError("user_id 长度必须为 1-128 个字符")

        sections = self._extract_sections(suffix, data)
        if not any(section.text.strip() for section in sections):
            raise DocumentValidationError("文档中没有可索引的文本内容")
        if sum(len(section.text) for section in sections) > self.max_extracted_characters:
            raise DocumentValidationError("文档解压或解析后的文本量超过限制", status_code=413)

        checksum = hashlib.sha256(data).hexdigest()
        for existing in self.store.list_documents(owner_id):
            if (
                existing.get("filename") == safe_name
                and existing.get("checksum") == checksum
            ):
                return IngestedDocument(**existing)
        document_id = hashlib.sha256(
            f"{owner_id}\0{safe_name}\0{checksum}".encode("utf-8")
        ).hexdigest()[:24]
        uploaded_at = datetime.now(UTC).isoformat()
        content_type = self.CONTENT_TYPES[suffix]
        raw_chunks: list[tuple[str, DocumentSection]] = []

        for section in sections:
            for chunk in self.store._chunk_text(
                section.text,
                self.store.chunk_size,
                self.store.chunk_overlap,
            ):
                context = [f"文档: {safe_name}"]
                if section.title:
                    context.append(f"章节: {section.title}")
                if section.page:
                    context.append(f"页码: {section.page}")
                context.append(chunk)
                raw_chunks.append(("\n".join(context), section))

        if not raw_chunks:
            raise DocumentValidationError("文档切块后没有可索引内容")
        if len(raw_chunks) > self.max_chunks:
            raise DocumentValidationError("文档切块数量超过限制", status_code=413)

        documents = []
        for index, (content, section) in enumerate(raw_chunks):
            documents.append(
                {
                    "content": content,
                    "source": safe_name,
                    "metadata": {
                        "owner_id": owner_id,
                        "document_id": document_id,
                        "filename": safe_name,
                        "content_type": content_type,
                        "declared_content_type": declared_content_type,
                        "size_bytes": len(data),
                        "checksum": checksum,
                        "uploaded_at": uploaded_at,
                        "chunk_index": index,
                        "chunk_count": len(raw_chunks),
                        "section_title": section.title,
                        "page": section.page,
                    },
                }
            )
        self.store.add_documents_batch(documents)
        self.store.save()
        return IngestedDocument(
            document_id=document_id,
            filename=safe_name,
            content_type=content_type,
            size_bytes=len(data),
            chunk_count=len(raw_chunks),
            uploaded_at=uploaded_at,
            checksum=checksum,
        )

    def ingest_directory(self, directory: str, owner_id: str = "public") -> list[IngestedDocument]:
        root = Path(directory)
        if not root.exists():
            return []
        indexed = []
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            if path.suffix.lower() not in self.CONTENT_TYPES:
                continue
            indexed.append(
                self.ingest_bytes(
                    filename=str(path.relative_to(root)),
                    data=path.read_bytes(),
                    owner_id=owner_id,
                )
            )
        return indexed

    @staticmethod
    def _safe_filename(filename: str) -> str:
        normalized = filename.replace("\\", "/")
        safe_name = Path(normalized).name.strip()
        if not safe_name or safe_name in {".", ".."}:
            raise DocumentValidationError("文件名无效")
        if len(safe_name) > 255:
            raise DocumentValidationError("文件名不能超过 255 个字符")
        if any(ord(character) < 32 for character in safe_name):
            raise DocumentValidationError("文件名包含非法控制字符")
        return safe_name

    def _extract_sections(self, suffix: str, data: bytes) -> list[DocumentSection]:
        try:
            if suffix == ".pdf":
                return self._extract_pdf(data)
            if suffix == ".docx":
                return self._extract_docx(data)
            text = self._decode_text(data)
            return self._extract_markdown(text) if suffix == ".md" else [DocumentSection(text)]
        except DocumentValidationError:
            raise
        except Exception as exc:
            raise DocumentValidationError(f"文档解析失败: {exc}") from exc

    @staticmethod
    def _decode_text(data: bytes) -> str:
        for encoding in ("utf-8-sig", "gb18030"):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise DocumentValidationError("文本文件编码必须是 UTF-8 或 GB18030")

    @staticmethod
    def _extract_markdown(text: str) -> list[DocumentSection]:
        sections = []
        title = None
        body = []
        for line in text.splitlines():
            heading = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
            if heading:
                if body:
                    sections.append(DocumentSection("\n".join(body), title=title))
                title = heading.group(1)
                body = []
            else:
                body.append(line)
        if body:
            sections.append(DocumentSection("\n".join(body), title=title))
        return sections or [DocumentSection(text)]

    def _extract_pdf(self, data: bytes) -> list[DocumentSection]:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise DocumentValidationError("不支持有密码的 PDF") from exc
        if len(reader.pages) > self.max_pages:
            raise DocumentValidationError(
                f"PDF 页数超过 {self.max_pages} 页限制",
                status_code=413,
            )
        return [
            DocumentSection(page.extract_text() or "", page=index)
            for index, page in enumerate(reader.pages, start=1)
        ]

    def _extract_docx(self, data: bytes) -> list[DocumentSection]:
        with zipfile.ZipFile(BytesIO(data)) as archive:
            expanded_size = sum(item.file_size for item in archive.infolist())
            if expanded_size > max(self.max_file_size * 5, 50 * 1024 * 1024):
                raise DocumentValidationError("DOCX 解压后大小超过限制", status_code=413)
        document = Document(BytesIO(data))
        sections = []
        title = None
        body = []
        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            if paragraph.style and paragraph.style.name.startswith("Heading"):
                if body:
                    sections.append(DocumentSection("\n".join(body), title=title))
                title = text
                body = []
            else:
                body.append(text)
        for table in document.tables:
            for row in table.rows:
                values = [cell.text.strip() for cell in row.cells]
                if any(values):
                    body.append(" | ".join(values))
        if body:
            sections.append(DocumentSection("\n".join(body), title=title))
        return sections
