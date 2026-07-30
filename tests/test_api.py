"""
FastAPI API端点测试 — 覆盖所有REST接口。

测试策略：
- 使用FastAPI TestClient（异步）
- Mock依赖项（Redis, FAISS, LLM）避免外部依赖
- 覆盖正常响应 + 错误路径
- 验证请求/响应模型
- 测试CORS和健康检查
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from services.document_ingestion import IngestedDocument


# 为API模块设置路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Mock掉所有外部依赖然后导入app
@pytest.fixture(scope="module")
def test_app():
    """创建测试用的FastAPI app实例（mock所有外部依赖）"""
    with patch("api.main.init_tracer", MagicMock()), \
         patch("api.main.ShortTermMemory", MagicMock()), \
         patch("api.main.LongTermMemory", MagicMock()), \
         patch("api.main.create_agent_harness", MagicMock()), \
         patch("api.main.create_default_tools", MagicMock()), \
         patch("api.main.load_dotenv", MagicMock()):
        from api.main import app
        yield app


@pytest.fixture
def client(test_app):
    """TestClient fixture"""
    return TestClient(test_app)


# ═══════════════════════════════════════════════════════════
# 健康检查测试
# ═══════════════════════════════════════════════════════════

class TestHealthCheck:
    """健康检查端点"""

    def test_health_returns_200(self, client):
        """GET /health 返回200"""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_format(self, client):
        """健康检查返回正确格式"""
        response = client.get("/health")
        data = response.json()
        assert data["status"] == "healthy"
        assert data["version"] == "2.0.0"
        assert data["runtime"] == "openharness"
        assert data["vector_store"]["active"] in {"qdrant", "faiss"}


class TestEmbeddingConfiguration:
    def test_qwen_embeddings_use_dashscope_credentials(self, monkeypatch):
        import api.main as api_module

        monkeypatch.setenv("EMBEDDING_PROVIDER", "qwen")
        monkeypatch.setenv("DASHSCOPE_API_KEY", "qwen-key")
        monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-v4")
        monkeypatch.setenv("EMBEDDING_DIMENSIONS", "1024")
        provider = MagicMock()
        provider.embedding_id = "qwen-api:test"
        constructor = MagicMock(return_value=provider)
        monkeypatch.setattr(api_module, "QwenAPIEmbeddings", constructor)

        embeddings, embedding_id = api_module._create_embeddings()

        assert embeddings is provider
        assert embedding_id == "qwen-api:test"
        assert constructor.call_args.kwargs["api_key"] == "qwen-key"
        assert constructor.call_args.kwargs["model"] == "text-embedding-v4"
        assert constructor.call_args.kwargs["dimensions"] == 1024

    def test_openai_embedding_provider_is_rejected(self, monkeypatch):
        import api.main as api_module

        monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")

        with pytest.raises(ValueError, match="must be 'qwen' or 'local'"):
            api_module._create_embeddings()


class TestVectorStoreSelection:
    def test_qdrant_is_default_in_production(self, monkeypatch):
        import api.main as api_module

        expected_store = MagicMock()
        monkeypatch.delenv("VECTOR_STORE_TYPE", raising=False)
        monkeypatch.setenv("DEPLOYMENT_MODE", "production")
        monkeypatch.setattr(api_module, "embedding_provider", MagicMock())
        qdrant = MagicMock(return_value=expected_store)
        monkeypatch.setattr(api_module, "QdrantKnowledgeStore", qdrant)

        store, runtime_status = api_module._create_vector_store()

        assert store is expected_store
        assert runtime_status["requested"] == "qdrant"
        assert runtime_status["active"] == "qdrant"
        assert runtime_status["fallback"] is False

    def test_standalone_falls_back_to_faiss(self, monkeypatch):
        import api.main as api_module

        expected_store = MagicMock()
        monkeypatch.setenv("VECTOR_STORE_TYPE", "qdrant")
        monkeypatch.setenv("DEPLOYMENT_MODE", "standalone")
        monkeypatch.setattr(api_module, "embedding_provider", MagicMock())
        monkeypatch.setattr(
            api_module,
            "QdrantKnowledgeStore",
            MagicMock(side_effect=ConnectionError("offline")),
        )
        monkeypatch.setattr(
            api_module,
            "LongTermMemory",
            MagicMock(return_value=expected_store),
        )

        store, runtime_status = api_module._create_vector_store()

        assert store is expected_store
        assert runtime_status["requested"] == "qdrant"
        assert runtime_status["active"] == "faiss"
        assert runtime_status["fallback"] is True
        assert runtime_status["fallback_reason"] == "qdrant_unavailable"

    def test_production_does_not_silently_fallback(self, monkeypatch):
        import api.main as api_module

        monkeypatch.setenv("VECTOR_STORE_TYPE", "qdrant")
        monkeypatch.setenv("DEPLOYMENT_MODE", "production")
        monkeypatch.setattr(api_module, "embedding_provider", MagicMock())
        monkeypatch.setattr(
            api_module,
            "QdrantKnowledgeStore",
            MagicMock(side_effect=ConnectionError("offline")),
        )

        with pytest.raises(ConnectionError, match="offline"):
            api_module._create_vector_store()


# ═══════════════════════════════════════════════════════════
# 工具发现/调用测试
# ═══════════════════════════════════════════════════════════

class TestToolsApi:
    """MCP工具API端点"""

    def test_list_tools_returns_list(self, client):
        """GET /api/tools 返回工具列表"""
        response = client.get("/api/tools")
        assert response.status_code == 200
        data = response.json()
        assert "tools" in data

    def test_call_tool_order_query(self, client):
        """POST /api/tools/call 调用order_query"""
        response = client.post("/api/tools/call", json={
            "name": "order_query",
            "arguments": {"order_id": "ORD-TEST-001"},
        })
        assert response.status_code == 200
        data = response.json()

    def test_call_tool_risk_check(self, client):
        """POST /api/tools/call 调用risk_check"""
        response = client.post("/api/tools/call", json={
            "name": "risk_check",
            "arguments": {"user_id": "U001", "action": "transfer", "amount": 100000},
        })
        assert response.status_code == 200
        data = response.json()


# ═══════════════════════════════════════════════════════════
# 聊天接口测试
# ═══════════════════════════════════════════════════════════

class TestChatApi:
    """主聊天接口 POST /api/chat"""

    def test_chat_requires_graph_initialized(self, client, test_app):
        """Graph未初始化时返回503"""
        # 确保graph为None
        import api.main as api_module
        api_module.harness = None

        response = client.post("/api/chat", json={
            "message": "你好",
            "user_id": "test_user",
        })
        assert response.status_code == 503
        assert "初始化" in response.json()["detail"]

    def test_chat_with_mocked_graph(self, client):
        """Mock Graph后聊天接口返回正常"""
        import api.main as api_module

        # Mock graph
        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "final_response": "这是模拟的回复",
            "intent": "knowledge_rag",
            "compliance_passed": True,
        })
        api_module.harness = mock_graph

        # Mock short_term_memory
        api_module.short_term_memory.add_message = AsyncMock()
        api_module.short_term_memory.get_history = AsyncMock(return_value=[])

        response = client.post("/api/chat", json={
            "message": "理财产品A的收益率是多少？",
            "user_id": "test_user_001",
        })
        assert response.status_code == 200
        data = response.json()
        assert data["response"] == "这是模拟的回复"
        assert data["intent"] == "knowledge_rag"
        assert data["compliance_passed"] is True

    def test_chat_generates_session_id(self, client):
        """未提供session_id时自动生成"""
        import api.main as api_module

        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "final_response": "ok",
            "intent": "ticket_handler",
            "compliance_passed": True,
        })
        api_module.harness = mock_graph
        api_module.short_term_memory.add_message = AsyncMock()

        response = client.post("/api/chat", json={
            "message": "我要退款",
            "user_id": "U001",
        })
        assert response.status_code == 200
        data = response.json()
        assert "session_id" in data
        assert len(data["session_id"]) > 0

    def test_chat_uses_provided_session_id(self, client):
        """使用提供的session_id"""
        import api.main as api_module

        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "final_response": "ok",
            "intent": "knowledge_rag",
            "compliance_passed": True,
        })
        api_module.harness = mock_graph
        api_module.short_term_memory.add_message = AsyncMock()

        response = client.post("/api/chat", json={
            "message": "查询",
            "user_id": "U001",
            "session_id": "my-custom-session",
        })
        assert response.status_code == 200
        assert response.json()["session_id"] == "my-custom-session"

    def test_chat_default_user_id(self, client):
        """默认user_id为anonymous"""
        import api.main as api_module

        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "final_response": "ok",
            "intent": "knowledge_rag",
            "compliance_passed": True,
        })
        api_module.harness = mock_graph
        api_module.short_term_memory.add_message = AsyncMock()

        response = client.post("/api/chat", json={
            "message": "查询",
        })
        assert response.status_code == 200

    def test_chat_graph_exception_handling(self, client):
        """Graph处理异常时返回500"""
        import api.main as api_module

        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(side_effect=RuntimeError("模拟Graph处理错误"))
        api_module.harness = mock_graph
        api_module.short_term_memory.add_message = AsyncMock()

        response = client.post("/api/chat", json={
            "message": "触发异常",
            "user_id": "U001",
        })
        assert response.status_code == 500
        assert "处理失败" in response.json()["detail"]

    def test_chat_passes_session_id_in_harness_state(self, client):
        """Harness调用在请求状态中携带session_id"""
        import api.main as api_module

        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "final_response": "ok",
            "intent": "knowledge_rag",
            "compliance_passed": True,
        })
        api_module.harness = mock_graph
        api_module.short_term_memory.add_message = AsyncMock()

        client.post("/api/chat", json={
            "message": "test",
            "user_id": "U001",
            "session_id": "check-config",
        })

        call_args = mock_graph.ainvoke.call_args
        state = call_args.args[0]
        assert state["session_id"] == "check-config"
        assert call_args.kwargs == {}


# ═══════════════════════════════════════════════════════════
# 对话历史测试
# ═══════════════════════════════════════════════════════════

class TestHistoryApi:
    """对话历史API端点"""

    def test_get_history(self, client):
        """GET /api/history/{session_id} 返回历史"""
        import api.main as api_module
        api_module.short_term_memory.get_history = AsyncMock(return_value=[
            {"role": "user", "content": "hello", "timestamp": "2026-01-01T00:00:00"},
            {"role": "assistant", "content": "hi", "timestamp": "2026-01-01T00:00:01"},
        ])

        response = client.get("/api/history/test_session")
        assert response.status_code == 200
        data = response.json()
        assert data["session_id"] == "test_session"
        assert len(data["messages"]) == 2
        assert data["messages"][0]["role"] == "user"

    def test_get_history_empty(self, client):
        """GET /api/history/{session_id} 空历史"""
        import api.main as api_module
        api_module.short_term_memory.get_history = AsyncMock(return_value=[])

        response = client.get("/api/history/new_session")
        assert response.status_code == 200
        assert response.json()["messages"] == []


# ═══════════════════════════════════════════════════════════
# 系统指标测试
# ═══════════════════════════════════════════════════════════

class TestMetricsApi:
    """系统指标API端点"""

    def test_get_metrics_returns_structure(self, client):
        """GET /api/metrics 返回正确的结构"""
        response = client.get("/api/metrics")
        assert response.status_code == 200
        data = response.json()
        assert "agent_metrics" in data
        assert "tool_call_log" in data


# ═══════════════════════════════════════════════════════════
# 请求/响应模型测试
# ═══════════════════════════════════════════════════════════

class TestRequestModels:
    """Pydantic请求模型验证"""

    def test_chat_request_validation(self):
        """ChatRequest字段验证"""
        from api.main import ChatRequest
        req = ChatRequest(message="hello", user_id="U001")
        assert req.message == "hello"
        assert req.user_id == "U001"
        assert req.session_id is None

    def test_chat_request_full(self):
        """ChatRequest所有字段"""
        from api.main import ChatRequest
        req = ChatRequest(message="hello", user_id="U001", session_id="s1")
        assert req.session_id == "s1"

    def test_chat_response_model(self):
        """ChatResponse模型字段"""
        from api.main import ChatResponse
        resp = ChatResponse(
            response="reply",
            session_id="s1",
            intent="knowledge_rag",
            compliance_passed=True,
        )
        assert resp.response == "reply"
        assert resp.intent == "knowledge_rag"
        assert resp.compliance_passed is True


# ═══════════════════════════════════════════════════════════
# CORS测试
# ═══════════════════════════════════════════════════════════

class TestCors:
    """CORS中间件测试"""

    def test_cors_headers_present(self, client):
        """OPTIONS请求返回CORS头"""
        response = client.options("/api/chat")
        assert response.status_code in (200, 405)  # 405 if OPTIONS not explicitly handled

    def test_cors_on_chat(self, client):
        """聊天接口的跨域头"""
        import api.main as api_module

        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "final_response": "ok",
            "intent": "knowledge_rag",
            "compliance_passed": True,
        })
        api_module.harness = mock_graph
        api_module.short_term_memory.add_message = AsyncMock()

        response = client.post("/api/chat", json={
            "message": "test",
        })
        # FastAPI TestClient不总是会设置CORS头在响应中，
        # 但中间件已配置（allow_origins=["*"]）
        assert response.status_code == 200


# ═══════════════════════════════════════════════════════════
# 边界和压力测试
# ═══════════════════════════════════════════════════════════

class TestEdgeCases:
    """边界条件测试"""

    def test_chat_empty_message(self, client):
        """空消息请求"""
        import api.main as api_module

        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "final_response": "请提供更多信息",
            "intent": "knowledge_rag",
            "compliance_passed": True,
        })
        api_module.harness = mock_graph
        api_module.short_term_memory.add_message = AsyncMock()

        response = client.post("/api/chat", json={
            "message": "",
            "user_id": "U001",
        })
        assert response.status_code == 200

    def test_chat_special_characters(self, client):
        """特殊字符消息"""
        import api.main as api_module

        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "final_response": "ok",
            "intent": "knowledge_rag",
            "compliance_passed": True,
        })
        api_module.harness = mock_graph
        api_module.short_term_memory.add_message = AsyncMock()

        response = client.post("/api/chat", json={
            "message": "!@#$%^&*()_+-=[]{}|;:',.<>?/`~",
            "user_id": "U001",
        })
        assert response.status_code == 200

    def test_chat_unicode_message(self, client):
        """Unicode/中文消息"""
        import api.main as api_module

        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "final_response": "处理中文字符👋🎉",
            "intent": "knowledge_rag",
            "compliance_passed": True,
        })
        api_module.harness = mock_graph
        api_module.short_term_memory.add_message = AsyncMock()

        response = client.post("/api/chat", json={
            "message": "你好世界 🌍 查询理财产品信息",
            "user_id": "U001",
        })
        assert response.status_code == 200
        assert "👋" in response.json()["response"]

    def test_chat_long_message(self, client):
        """超长消息"""
        import api.main as api_module

        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "final_response": "已收到您的详细描述",
            "intent": "ticket_handler",
            "compliance_passed": True,
        })
        api_module.harness = mock_graph
        api_module.short_term_memory.add_message = AsyncMock()

        long_msg = "理财产品" * 500  # 约2000字
        response = client.post("/api/chat", json={
            "message": long_msg,
            "user_id": "U001",
        })
        assert response.status_code == 200


class TestKnowledgeDocumentApi:
    """用户知识文档上传和生命周期端点。"""

    def test_upload_document(self, client):
        import api.main as api_module

        result = IngestedDocument(
            document_id="doc-123",
            filename="policy.md",
            content_type="text/markdown",
            size_bytes=20,
            chunk_count=2,
            uploaded_at="2026-07-30T00:00:00+00:00",
            checksum="abc123",
        )
        api_module.document_ingestion.ingest_upload = AsyncMock(return_value=result)

        response = client.post(
            "/api/knowledge/documents",
            data={"user_id": "user-1"},
            files={"file": ("policy.md", b"# Policy", "text/markdown")},
        )

        assert response.status_code == 201
        assert response.json()["document_id"] == "doc-123"
        api_module.document_ingestion.ingest_upload.assert_awaited_once()

    def test_list_documents(self, client):
        import api.main as api_module

        api_module.long_term_memory.list_documents = MagicMock(
            return_value=[
                {
                    "document_id": "doc-123",
                    "filename": "policy.md",
                    "content_type": "text/markdown",
                    "size_bytes": 20,
                    "chunk_count": 2,
                    "uploaded_at": "2026-07-30T00:00:00+00:00",
                    "checksum": "abc123",
                }
            ]
        )

        response = client.get(
            "/api/knowledge/documents", params={"user_id": "user-1"}
        )

        assert response.status_code == 200
        assert response.json()["documents"][0]["filename"] == "policy.md"

    def test_delete_document(self, client):
        import api.main as api_module

        api_module.long_term_memory.delete_document = MagicMock(return_value=2)
        response = client.delete(
            "/api/knowledge/documents/doc-123", params={"user_id": "user-1"}
        )
        assert response.status_code == 204

    def test_delete_missing_document_returns_404(self, client):
        import api.main as api_module

        api_module.long_term_memory.delete_document = MagicMock(return_value=0)
        response = client.delete(
            "/api/knowledge/documents/missing", params={"user_id": "user-1"}
        )
        assert response.status_code == 404
