"""
pytest共享fixtures和mock工具 — 为所有测试模块提供统一的测试基础设施。

覆盖范围：
- LLM Mock（ChatOpenAI），无需真实API调用
- MCPToolServer 实例
- 三层Memory实例
- 各Agent实例（含mock LLM注入）
- 预置测试数据
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


os.environ.setdefault("EMBEDDING_PROVIDER", "local")


# 确保项目根目录在 sys.path 中
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ─── LLM Mock 工具 ───

def make_llm_response(content: str) -> MagicMock:
    """创建模拟的LLM响应对象，ainvoke返回指定内容"""
    mock_msg = MagicMock()
    mock_msg.content = content
    mock_msg.type = "ai"

    mock_response = MagicMock()
    mock_response.content = content

    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(return_value=mock_msg)
    mock_llm.invoke = MagicMock(return_value=mock_msg)

    return mock_llm


def make_llm_ainvoke_fn(responses: list[str]):
    """创建一个ainvoke mock，按顺序返回不同内容（用于多步对话）"""
    async def side_effect(*args, **kwargs):
        content = responses.pop(0) if responses else "{}"
        mock_msg = MagicMock()
        mock_msg.content = content
        return mock_msg

    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(side_effect=side_effect)
    mock_llm.invoke = MagicMock()
    return mock_llm


# ─── MCP Server Fixtures ───

@pytest.fixture
def mcp_server():
    """空MCPToolServer实例（未注册工具）"""
    from tooling.mcp_server import MCPToolServer
    return MCPToolServer()


@pytest.fixture
def mcp_server_with_tools():
    """已注册默认工具的MCPToolServer实例"""
    from tooling.mcp_server import MCPToolServer, create_default_tools
    return create_default_tools(MCPToolServer())


# ─── Memory Fixtures ───

@pytest.fixture
def working_memory():
    """工作记忆实例"""
    from memory.working_memory import WorkingMemory
    return WorkingMemory()


@pytest.fixture
def short_term_memory():
    """短期记忆实例（使用内存回退，不依赖Redis）"""
    from memory.short_term import ShortTermMemory
    return ShortTermMemory(redis_url="redis://localhost:9999/0")


@pytest.fixture
def long_term_memory():
    """长期记忆实例（使用内存回退，不依赖FAISS文件）"""
    from memory.long_term import LongTermMemory
    return LongTermMemory()


# ─── LLM Fixtures ───

@pytest.fixture
def mock_llm_json(json_content: str = "{}"):
    """返回一个返回JSON字符串的mock LLM"""
    return make_llm_response(json_content)


@pytest.fixture
def mock_llm_knowledge():
    """模拟知识检索Agent的LLM（rewrite + gate + rerank + answer）"""
    return make_llm_ainvoke_fn([
        "理财产品A年化收益率查询",           # Query rewrite
        '{"answerable":true,"confidence":0.95,"supporting_indices":[0]}',
        '{"indices":[0,1]}',                 # Rerank indices
        "根据我们的产品信息，理财产品A的年化收益率为3.5%-5.2%。以上信息仅供参考，具体以合同条款为准。",  # Generate answer
    ])


@pytest.fixture
def mock_llm_intent():
    """模拟意图识别Agent的LLM"""
    return make_llm_response("""
{
    "primary_intent": "consultation",
    "secondary_intent": "product_inquiry",
    "confidence": 0.95,
    "entities": {"product": "理财产品A"},
    "suggested_agent": "knowledge_rag"
}
""")


@pytest.fixture
def mock_llm_ticket():
    """模拟工单处理Agent的LLM"""
    return make_llm_response("""
{
    "action": "create",
    "ticket_type": "refund",
    "priority": "high",
    "summary": "用户申请退款理财产品A",
    "details": "用户表示购买后不满意，申请7天内退款"
}
""")


@pytest.fixture
def mock_llm_compliance():
    """模拟合规审查Agent的LLM"""
    return make_llm_response("""
{
    "passed": true,
    "risk_level": "low",
    "violations": [],
    "suggestions": []
}
""")


@pytest.fixture
def mock_llm_supervisor():
    """模拟Supervisor的LLM（路由决策 + 综合回复）"""
    return make_llm_ainvoke_fn([
        "knowledge_rag",    # 路由：知识检索
        "final response",   # 综合（通常不走到这一步）
    ])


# ─── Agent Fixtures ───

@pytest.fixture
def intent_router_agent(mock_llm_intent):
    """意图路由Agent（含mock LLM）"""
    from agents.intent_router import IntentRouterAgent
    return IntentRouterAgent(mock_llm_intent)


@pytest.fixture
def knowledge_rag_agent(mock_llm_knowledge, long_term_memory):
    """知识检索Agent（含mock LLM和预设知识库）"""
    from agents.knowledge_rag import KnowledgeRAGAgent

    long_term_memory.add_document(
        content="理财产品A年化收益率为3.5%-5.2%，投资期限为6个月至3年。",
        source="product_faq.md",
    )
    long_term_memory.add_document(
        content="退款政策：购买后7天内可申请无理由退款。",
        source="refund_policy.md",
    )

    return KnowledgeRAGAgent(mock_llm_knowledge, long_term_memory)


@pytest.fixture
def ticket_handler_agent(mock_llm_ticket):
    """工单处理Agent（含mock LLM）"""
    from agents.ticket_handler import TicketHandlerAgent
    return TicketHandlerAgent(mock_llm_ticket)


@pytest.fixture
def compliance_checker_agent(mock_llm_compliance):
    """合规审查Agent（含mock LLM）"""
    from agents.compliance_checker import ComplianceCheckerAgent
    return ComplianceCheckerAgent(mock_llm_compliance)


# ─── Graph State Fixtures ───

@pytest.fixture
def base_state():
    """基础AgentState fixture"""
    from langchain_core.messages import HumanMessage
    return {
        "messages": [HumanMessage(content="理财产品A的收益率是多少？")],
        "user_id": "test_user_001",
        "session_id": "test_session_001",
        "intent": "",
        "sub_results": {},
        "compliance_passed": True,
        "final_response": "",
        "current_agent": "",
        "retry_count": 0,
    }


# ─── Test Helpers ───

@pytest.fixture
def assert_jsonrpc_response():
    """验证JSON-RPC 2.0响应格式的辅助函数"""
    def _assert(response: dict, expected_id: int = 1):
        assert response.get("jsonrpc") == "2.0", f"缺少jsonrpc版本字段: {response}"
        assert "id" in response, f"缺少id字段: {response}"
        if "error" in response:
            assert "result" not in response, f"error和result不应同时存在: {response}"
        if "result" in response:
            assert "error" not in response, f"result和error不应同时存在: {response}"
    return _assert


@pytest.fixture
def any_order_id():
    """生成随机订单号的辅助函数"""
    import uuid
    return f"ORD-{uuid.uuid4().hex[:8].upper()}"
