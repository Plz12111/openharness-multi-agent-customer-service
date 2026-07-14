"""
长期记忆 — 基于向量数据库的持久化记忆
存储用户画像、历史工单、知识库文档等需要持久化的信息。
使用本地特征哈希生成向量，并通过FAISS做相似度检索。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None


class LongTermMemory:
    """
    长期记忆：基于本地embedding和FAISS的向量检索。

    特点：
    - 使用本地feature hashing生成固定维度embedding
    - 基于FAISS IndexFlatIP做向量相似度检索
    - 持久化到磁盘，跨会话保持
    - 支持增量更新和批量导入
    - 生产环境可替换为真实embedding模型和Milvus/Pinecone

    文档分块策略：
    - 固定长度分块 (512 tokens) + 重叠窗口 (128 tokens)
    - 按段落自然分割优先
    """

    def __init__(
        self,
        index_path: str = "./vector_store/faiss_index",
        embedding_dim: int = 1536,
    ):
        self.index_path = Path(index_path)
        self.embedding_dim = embedding_dim
        self._documents: list[dict[str, Any]] = []
        self._index = None
        self._init_index()

    def _init_index(self):
        """初始化FAISS索引；向量已归一化，因此内积可近似余弦相似度。"""
        if faiss is None:
            self._index = None
            return

        metadata_path = self.index_path.with_suffix(".meta.json")
        if self.index_path.exists():
            try:
                self._index = faiss.read_index(str(self.index_path))
                if metadata_path.exists():
                    with open(metadata_path, "r", encoding="utf-8") as f:
                        self._documents = json.load(f)
            except Exception:
                self._index = faiss.IndexFlatIP(self.embedding_dim)
        else:
            self._index = faiss.IndexFlatIP(self.embedding_dim)

    def _normalize_text(self, text: str) -> str:
        """统一文本格式，降低标点、大小写、空白对检索的影响。"""
        normalized = text.lower()
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized.strip()

    def _extract_embedding_features(self, text: str) -> dict[str, float]:
        """
        提取可解释的本地 embedding 特征。

        这里不调用外部 embedding API，而是把文本拆成词、中文字符 n-gram
        和数字特征。相似文本会共享部分特征，因此适合本项目做轻量RAG演示。
        """
        normalized = self._normalize_text(text)
        features: dict[str, float] = {}

        def add_feature(name: str, weight: float = 1.0) -> None:
            if not name:
                return
            features[name] = features.get(name, 0.0) + weight

        # 英文、数字、混合 token，例如 order123、python、3.5。
        for token in re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)?", normalized):
            add_feature(f"word:{token}", 1.0)

        # 金融客服里数字很关键：收益率、金额、期限等通常通过数字区分。
        for number in re.findall(r"\d+(?:\.\d+)?%?", normalized):
            add_feature(f"number:{number}", 1.4)

        chinese_chars = re.findall(r"[\u4e00-\u9fff]", normalized)

        # 单字特征召回更宽，适合短查询。
        for char in chinese_chars:
            add_feature(f"zh_char:{char}", 0.25)

        # 2/3-gram 特征比单字更有区分度，例如“理财”“收益率”“开户”。
        for n, weight in ((2, 1.0), (3, 1.35)):
            for i in range(len(chinese_chars) - n + 1):
                gram = "".join(chinese_chars[i:i + n])
                add_feature(f"zh_{n}gram:{gram}", weight)

        return features

    def _feature_to_index_and_sign(self, feature: str) -> tuple[int, float]:
        """
        将任意字符串特征稳定映射到向量维度。

        使用 blake2b 而不是 Python 内置 hash，是因为内置 hash 默认带随机盐，
        不同进程会变化，不适合持久化向量索引。
        """
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        index = value % self.embedding_dim
        sign = 1.0 if (value >> 63) == 0 else -1.0
        return index, sign

    def _embed_text(self, text: str) -> np.ndarray:
        """
        根据本地文本特征生成固定维度、单位长度的 embedding。

        流程：
        1. 文本规范化
        2. 提取词、数字、中文 n-gram 特征
        3. 使用 feature hashing 映射到 embedding_dim 维
        4. 按词频做 sqrt 缩放，避免高频特征过度主导
        5. L2 归一化，使 FAISS IndexFlatIP 等价于 cosine similarity
        """
        vec = np.zeros(self.embedding_dim, dtype=np.float32)
        features = self._extract_embedding_features(text)

        for feature, weight in features.items():
            index, sign = self._feature_to_index_and_sign(feature)
            vec[index] += sign * math.sqrt(weight)

        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            return vec
        return vec / norm

    def add_document(self, content: str, source: str = "", metadata: dict | None = None) -> str:
        """添加文档到向量库"""
        doc_id = hashlib.md5(content.encode()).hexdigest()[:12]

        doc = {
            "id": doc_id,
            "content": content,
            "source": source,
            "metadata": metadata or {},
        }
        self._documents.append(doc)

        if self._index is not None:
            embedding = self._embed_text(content)
            self._index.add(embedding.reshape(1, -1))

        return doc_id

    def add_documents_batch(self, documents: list[dict]) -> list[str]:
        """批量添加文档"""
        doc_ids = []
        for doc in documents:
            doc_id = self.add_document(
                content=doc.get("content", ""),
                source=doc.get("source", ""),
                metadata=doc.get("metadata", {}),
            )
            doc_ids.append(doc_id)
        return doc_ids

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """使用本地embedding执行向量相似度检索。"""
        if self._index is None or not self._documents:
            return self._fallback_search(query, top_k)

        query_vec = self._embed_text(query).reshape(1, -1)
        scores, indices = self._index.search(query_vec, min(top_k, len(self._documents)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._documents):
                continue
            doc = self._documents[idx].copy()
            doc["score"] = float(score)
            results.append(doc)

        return results

    def _fallback_search(self, query: str, top_k: int) -> list[dict]:
        """当FAISS不可用时的关键词回退搜索"""
        scored = []
        query_terms = set(query.lower().split())

        for doc in self._documents:
            content_lower = doc["content"].lower()
            score = sum(1 for term in query_terms if term in content_lower)
            if score > 0:
                scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]

    def save(self):
        """持久化索引到磁盘"""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        if self._index is not None:
            faiss.write_index(self._index, str(self.index_path))

        metadata_path = self.index_path.with_suffix(".meta.json")
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(self._documents, f, ensure_ascii=False, indent=2)

    def load_knowledge_base(self, kb_dir: str) -> int:
        """从目录批量加载知识库文档"""
        kb_path = Path(kb_dir)
        if not kb_path.exists():
            return 0

        count = 0
        for file_path in kb_path.glob("**/*.txt"):
            content = file_path.read_text(encoding="utf-8")
            chunks = self._chunk_text(content)
            for chunk in chunks:
                self.add_document(
                    content=chunk,
                    source=str(file_path.name),
                    metadata={"file": str(file_path)},
                )
                count += 1

        return count

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = 512, overlap: int = 128) -> list[str]:
        """
        文本分块：固定长度 + 重叠窗口。
        优先按段落分割，段落过长则按句子分割。
        """
        paragraphs = text.split("\n\n")
        chunks = []
        current_chunk = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current_chunk) + len(para) <= chunk_size:
                current_chunk += para + "\n\n"
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
                    current_chunk = overlap_text + para + "\n\n"
                else:
                    sentences = para.replace("。", "。\n").replace(".", ".\n").split("\n")
                    for sentence in sentences:
                        sentence = sentence.strip()
                        if not sentence:
                            continue
                        if len(current_chunk) + len(sentence) <= chunk_size:
                            current_chunk += sentence
                        else:
                            if current_chunk:
                                chunks.append(current_chunk.strip())
                            current_chunk = sentence

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks if chunks else [text[:chunk_size]]
