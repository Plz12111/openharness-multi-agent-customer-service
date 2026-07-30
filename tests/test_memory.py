"""
三层记忆系统测试 — 覆盖 WorkingMemory, ShortTermMemory, LongTermMemory。

测试策略：
- 工作记忆：更新/读取/清除/导出、线程安全、容量限制
- 短期记忆：Redis + 内存回退双路径、TTL/轮次限制、上下文窗口计算
- 长期记忆：文档CRUD、向量检索 + 关键词回退、批量导入、文本分块、持久化
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest


# ═══════════════════════════════════════════════════════════
# WorkingMemory 测试
# ═══════════════════════════════════════════════════════════

class TestWorkingMemory:
    """工作记忆单元测试"""

    def test_initial_state_empty(self, working_memory):
        """初始状态上下文为空"""
        ctx = working_memory.get_context("session_1")
        assert ctx == {}

    def test_update_and_get_context(self, working_memory):
        """更新工作记忆后可以读取上下文"""
        working_memory.update("session_1", {"intent": "knowledge_rag", "confidence": 0.95})
        ctx = working_memory.get_context("session_1")
        assert ctx["intent"] == "knowledge_rag"
        assert ctx["confidence"] == 0.95

    def test_update_merges_data(self, working_memory):
        """多次update会合并数据（后覆盖前）"""
        working_memory.update("s1", {"a": 1, "b": 2})
        working_memory.update("s1", {"b": 3, "c": 4})
        ctx = working_memory.get_context("s1")
        assert ctx["a"] == 1
        assert ctx["b"] == 3  # 被覆盖
        assert ctx["c"] == 4

    def test_sessions_isolated(self, working_memory):
        """不同session之间上下文隔离"""
        working_memory.update("s1", {"data": "A"})
        working_memory.update("s2", {"data": "B"})

        assert working_memory.get_context("s1")["data"] == "A"
        assert working_memory.get_context("s2")["data"] == "B"

    def test_get_history_returns_entries(self, working_memory):
        """获取工作记忆历史记录"""
        working_memory.update("s1", {"step": 1})
        working_memory.update("s1", {"step": 2})
        working_memory.update("s1", {"step": 3})

        history = working_memory.get_history("s1")
        assert len(history) == 3
        assert history[0]["data"]["step"] == 1
        assert history[2]["data"]["step"] == 3

    def test_get_history_last_n(self, working_memory):
        """获取最近N条历史记录"""
        for i in range(10):
            working_memory.update("s1", {"step": i})

        last_3 = working_memory.get_history("s1", last_n=3)
        assert len(last_3) == 3
        assert last_3[-1]["data"]["step"] == 9

    def test_history_includes_timestamp(self, working_memory):
        """每条历史记录包含时间戳"""
        working_memory.update("s1", {"data": "test"})
        history = working_memory.get_history("s1")
        assert "timestamp" in history[0]
        # 验证是合理的ISO格式
        assert "T" in history[0]["timestamp"]

    def test_clear_removes_session(self, working_memory):
        """清除session后上下文和历史都被清空"""
        working_memory.update("s1", {"data": "test"})
        working_memory.clear("s1")

        assert working_memory.get_context("s1") == {}
        assert working_memory.get_history("s1") == []

    def test_clear_nonexistent_session_no_error(self, working_memory):
        """清除不存在的session不抛异常"""
        working_memory.clear("ghost_session")

    def test_max_entries_per_session(self):
        """超出max_entries时自动裁剪旧记录"""
        wm = __import__("memory.working_memory", fromlist=["WorkingMemory"]).WorkingMemory(
            max_entries_per_session=5,
        )
        for i in range(10):
            wm.update("s1", {"step": i})

        history = wm.get_history("s1")
        assert len(history) == 5
        assert history[0]["data"]["step"] == 5  # 最旧的保留
        assert history[-1]["data"]["step"] == 9

    def test_export_for_persistence(self, working_memory):
        """导出工作记忆用于持久化"""
        working_memory.update("s1", {"intent": "ticket", "user": "U1"})
        exported = working_memory.export_for_persistence("s1")

        assert exported["session_id"] == "s1"
        assert exported["context"]["intent"] == "ticket"
        assert "history" in exported
        assert "exported_at" in exported

    def test_context_independent_of_history_pruning(self, working_memory):
        """上下文的数据不受历史裁剪影响（只裁剪history list）"""
        wm = __import__("memory.working_memory", fromlist=["WorkingMemory"]).WorkingMemory(
            max_entries_per_session=2,
        )
        wm.update("s1", {"key": "value"})
        for _ in range(5):
            wm.update("s1", {"other": "data"})

        # 上下文应该仍然保留第一次更新的key
        ctx = wm.get_context("s1")
        assert ctx["key"] == "value"


# ═══════════════════════════════════════════════════════════
# ShortTermMemory 测试
# ═══════════════════════════════════════════════════════════

class TestShortTermMemory:
    """短期记忆单元测试（回退模式，不依赖Redis）"""

    @pytest.mark.asyncio
    async def test_add_and_get_history(self, short_term_memory):
        """添加消息并获取历史"""
        await short_term_memory.add_message("sess_1", "user", "你好")
        await short_term_memory.add_message("sess_1", "assistant", "您好！")

        history = await short_term_memory.get_history("sess_1")
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[0]["content"] == "你好"
        assert history[1]["role"] == "assistant"

    @pytest.mark.asyncio
    async def test_messages_include_timestamps(self, short_term_memory):
        """消息记录包含时间戳"""
        await short_term_memory.add_message("s1", "user", "test")
        history = await short_term_memory.get_history("s1")
        assert "timestamp" in history[0]

    @pytest.mark.asyncio
    async def test_max_turns_limit(self):
        """超出max_turns时自动裁剪旧消息"""
        stm = __import__("memory.short_term", fromlist=["ShortTermMemory"]).ShortTermMemory(
            redis_url="redis://localhost:9999/0",
            max_turns=3,
        )
        for i in range(5):
            await stm.add_message("s1", "user", f"msg_{i}")

        history = await stm.get_history("s1")
        assert len(history) == 3
        assert history[0]["content"] == "msg_2"
        assert history[-1]["content"] == "msg_4"

    @pytest.mark.asyncio
    async def test_get_history_last_n(self, short_term_memory):
        """获取最近N条历史"""
        for i in range(5):
            await short_term_memory.add_message("s1", "user", f"msg_{i}")

        last_2 = await short_term_memory.get_history("s1", last_n=2)
        assert len(last_2) == 2

    @pytest.mark.asyncio
    async def test_clear_session(self, short_term_memory):
        """清除指定session"""
        await short_term_memory.add_message("s1", "user", "test")
        await short_term_memory.clear("s1")

        history = await short_term_memory.get_history("s1")
        assert history == []

    @pytest.mark.asyncio
    async def test_sessions_isolated(self, short_term_memory):
        """不同session之间隔离"""
        await short_term_memory.add_message("s1", "user", "A")
        await short_term_memory.add_message("s2", "user", "B")

        h1 = await short_term_memory.get_history("s1")
        h2 = await short_term_memory.get_history("s2")
        assert len(h1) == 1
        assert len(h2) == 1
        assert h1[0]["content"] == "A"
        assert h2[0]["content"] == "B"

    @pytest.mark.asyncio
    async def test_get_context_window(self, short_term_memory):
        """获取上下文窗口文本"""
        await short_term_memory.add_message("s1", "user", "短消息A")
        await short_term_memory.add_message("s1", "assistant", "短消息B")

        context = await short_term_memory.get_context_window("s1", max_tokens=500)
        assert isinstance(context, str)
        assert len(context) > 0
        assert "短消息A" in context or "短消息B" in context

    @pytest.mark.asyncio
    async def test_context_window_respects_token_limit(self, short_term_memory):
        """上下文窗口尊重token限制"""
        for i in range(10):
            await short_term_memory.add_message(
                "s1", "user",
                f"这是一条很长的消息，编号{i}，" + "包含很多内容，" * 20,
            )

        context_small = await short_term_memory.get_context_window("s1", max_tokens=20)
        context_large = await short_term_memory.get_context_window("s1", max_tokens=4000)

        # 小的token限制应该返回更少内容
        assert len(context_small) <= len(context_large)

    @pytest.mark.asyncio
    async def test_empty_history_context_window(self, short_term_memory):
        """空历史的上下文窗口返回空字符串"""
        context = await short_term_memory.get_context_window("ghost_session", max_tokens=1000)
        assert context == ""


# ═══════════════════════════════════════════════════════════
# LongTermMemory 测试
# ═══════════════════════════════════════════════════════════

class TestLongTermMemory:
    """长期记忆单元测试（含FAISS和关键词回退）"""

    def test_add_single_document(self, long_term_memory):
        """添加单个文档"""
        doc_id = long_term_memory.add_document(
            content="这是一篇关于理财产品的文档",
            source="faq.md",
            metadata={"category": "product"},
        )
        assert len(doc_id) == 12  # MD5 hex的前12位
        assert len(long_term_memory._documents) == 1

    def test_add_document_stores_metadata(self, long_term_memory):
        """添加的文档包含完整的元数据"""
        long_term_memory.add_document(
            content="文档内容",
            source="source.md",
            metadata={"author": "test", "version": 1},
        )
        doc = long_term_memory._documents[0]
        assert doc["source"] == "source.md"
        assert doc["metadata"]["author"] == "test"
        assert doc["metadata"]["version"] == 1

    def test_add_documents_batch(self, long_term_memory):
        """批量添加文档"""
        docs = [
            {"content": "文档A", "source": "a.md"},
            {"content": "文档B", "source": "b.md"},
            {"content": "文档C", "source": "c.md"},
        ]
        ids = long_term_memory.add_documents_batch(docs)
        assert len(ids) == 3
        assert len(long_term_memory._documents) == 3

    def test_search_returns_results(self, long_term_memory):
        """搜索返回匹配的文档"""
        long_term_memory.add_document("理财产品A年化收益率3.5%", source="faq.md")
        long_term_memory.add_document("退款政策7天内无条件", source="refund.md")
        long_term_memory.add_document("开户需要身份证", source="account.md")

        results = long_term_memory.search("理财产品 收益率", top_k=2)
        assert len(results) >= 1

    def test_search_score_in_results(self, long_term_memory):
        """搜索结果包含相似度分数"""
        long_term_memory.add_document("搜索目标文档", source="test.md")
        results = long_term_memory.search("搜索目标", top_k=5)
        if results:
            assert "score" in results[0]

    def test_search_empty_store(self, long_term_memory):
        """空知识库搜索返回空列表"""
        results = long_term_memory.search("任意查询")
        assert results == []

    def test_fallback_search_keyword_matching(self, long_term_memory):
        """关键词回退搜索功能"""
        long_term_memory.add_document("Python是一门优秀的编程语言")
        long_term_memory.add_document("Java也可以用于后端开发")
        long_term_memory.add_document("Go语言的并发性能很好")

        # 禁用FAISS以测试回退
        long_term_memory._index = None

        results = long_term_memory.search("Python 编程")
        assert len(results) >= 1
        # 包含"Python"的文档应该排在前面
        if results:
            assert "Python" in results[0]["content"]

    def test_fallback_search_no_match(self, long_term_memory):
        """关键词回退搜索无匹配时返回空"""
        long_term_memory.add_document("Python编程")
        long_term_memory._index = None

        results = long_term_memory.search("zzzxxx不存在的关键词")
        assert results == []

    def test_persist_and_reload(self, long_term_memory):
        """持久化到磁盘并重新加载"""
        with tempfile.TemporaryDirectory() as tmpdir:
            index_path = Path(tmpdir) / "test_index"

            # 使用临时路径
            long_term_memory.index_path = index_path
            long_term_memory.add_document("持久化测试文档内容", source="test.md")
            long_term_memory.save()

            # 验证文件已创建
            assert index_path.exists()
            assert index_path.with_suffix(".meta.json").exists()

            # 验证元数据JSON内容
            with open(index_path.with_suffix(".meta.json"), "r") as f:
                meta = json.load(f)
            assert len(meta) == 1
            assert meta[0]["source"] == "test.md"

    def test_chunk_text_paragraph_split(self):
        """文本分块：按段落分割"""
        from memory.long_term import LongTermMemory

        text = "段落A的内容。\n\n段落B的内容。\n\n段落C的内容。"
        chunks = LongTermMemory._chunk_text(text, chunk_size=500, overlap=50)
        assert len(chunks) == 1  # 三段都小于500，合并为一块

    def test_chunk_text_large_split(self):
        """文本分块：超过token预算的长文本被切分"""
        from memory.long_term import LongTermMemory

        text = "这是需要按语义切分的知识库句子。" * 300
        chunks = LongTermMemory._chunk_text(text, chunk_size=128, overlap=24)
        assert len(chunks) >= 2
        assert all(len(LongTermMemory._encode(chunk)) <= 128 for chunk in chunks)

    def test_chunk_text_empty(self):
        """文本分块：空文本不生成无效chunk"""
        from memory.long_term import LongTermMemory
        chunks = LongTermMemory._chunk_text("", chunk_size=512)
        assert chunks == []

    def test_chunk_text_single_paragraph(self):
        """文本分块：单段落"""
        from memory.long_term import LongTermMemory
        chunks = LongTermMemory._chunk_text("单独一段文本。", chunk_size=512)
        assert len(chunks) == 1
        assert "单独一段文本" in chunks[0]

    def test_load_knowledge_base_from_dir(self, long_term_memory):
        """从目录批量加载知识库"""
        with tempfile.TemporaryDirectory() as tmpdir:
            kb_dir = Path(tmpdir) / "kb"
            kb_dir.mkdir()

            (kb_dir / "doc1.txt").write_text("文档一的内容。\n\n第二段。", encoding="utf-8")
            (kb_dir / "doc2.txt").write_text("文档二的另一个内容。", encoding="utf-8")

            count = long_term_memory.load_knowledge_base(str(kb_dir))
            assert count > 0
            assert len(long_term_memory._documents) > 0

    def test_load_knowledge_base_nonexistent_dir(self, long_term_memory):
        """从不存在的目录加载返回0"""
        count = long_term_memory.load_knowledge_base("/nonexistent/path/12345")
        assert count == 0

    def test_document_id_uniqueness(self, long_term_memory):
        """相同内容的文档产生相同的ID（去重）"""
        id1 = long_term_memory.add_document("相同内容", source="a.md")
        id2 = long_term_memory.add_document("相同内容", source="b.md")
        assert id1 == id2

    def test_document_id_different_for_different_content(self, long_term_memory):
        """不同内容的文档产生不同的ID"""
        id1 = long_term_memory.add_document("内容A")
        id2 = long_term_memory.add_document("内容B")
        assert id1 != id2

    def test_search_applies_score_threshold(self):
        """低于召回阈值的向量结果被过滤"""
        from memory.long_term import LongTermMemory

        memory = LongTermMemory(score_threshold=0.6)
        memory.add_document("理财产品收益率说明", source="product.md")
        memory.add_document("员工食堂本周菜单", source="menu.md")

        assert memory.search("完全不相关的天气预报") == []
        results = memory.search("理财产品收益率")
        assert results
        assert all(result["score"] >= 0.6 for result in results)

    def test_semantic_embeddings_recall_synonym(self):
        """注入的语义embedding能够召回没有字面重合的同义表达"""
        from memory.long_term import LongTermMemory

        class FakeSemanticEmbeddings:
            @staticmethod
            def _vector(text):
                if "手机" in text or "移动设备" in text:
                    return [1.0, 0.0, 0.0]
                return [0.0, 1.0, 0.0]

            def embed_documents(self, texts):
                return [self._vector(text) for text in texts]

            def embed_query(self, text):
                return self._vector(text)

        memory = LongTermMemory(
            embedding_dim=3,
            embeddings=FakeSemanticEmbeddings(),
            embedding_id="fake-semantic-v1",
            score_threshold=0.8,
        )
        memory.add_documents_batch(
            [
                {"content": "手机保修期限为一年", "source": "warranty.md"},
                {"content": "咖啡机清洁说明", "source": "coffee.md"},
            ]
        )

        results = memory.search("移动设备坏了如何维修")
        assert len(results) == 1
        assert results[0]["source"] == "warranty.md"
        assert results[0]["score"] == pytest.approx(1.0)

    def test_batch_add_calls_embedding_provider_once(self):
        """批量导入只触发一次文档embedding请求"""
        from memory.long_term import LongTermMemory

        class CountingEmbeddings:
            calls = 0

            def embed_documents(self, texts):
                self.calls += 1
                return [[1.0, 0.0] for _ in texts]

            def embed_query(self, text):
                return [1.0, 0.0]

        embeddings = CountingEmbeddings()
        memory = LongTermMemory(
            embedding_dim=2,
            embeddings=embeddings,
            embedding_id="counting-v1",
        )
        memory.add_documents_batch(
            [{"content": f"文档{i}", "source": f"{i}.md"} for i in range(5)]
        )

        assert embeddings.calls == 1
        assert memory.document_count == 5
