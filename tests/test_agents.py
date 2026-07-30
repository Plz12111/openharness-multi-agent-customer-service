"""
Agent单元测试 — 覆盖 IntentRouter, KnowledgeRAG, TicketHandler, ComplianceChecker。

测试策略：
- 使用mock LLM避免真实API调用
- 测试每个Agent的独立处理逻辑（非Graph节点模式）
- 覆盖正常路径 + 错误/边界路径
- 合规审查Agent两阶段检查的独立测试
"""

from __future__ import annotations

import re
from unittest.mock import AsyncMock, MagicMock

import pytest

from langchain_core.messages import HumanMessage, SystemMessage

from agents.intent_router import IntentRouterAgent, IntentCategory, IntentResult
from agents.knowledge_rag import KnowledgeRAGAgent
from agents.ticket_handler import TicketHandlerAgent, TicketStore, TicketStatus, TicketPriority
from agents.compliance_checker import ComplianceCheckerAgent, ComplianceResult


# ═══════════════════════════════════════════════════════════
# IntentRouterAgent 测试
# ═══════════════════════════════════════════════════════════

class TestIntentRouterAgent:
    """意图路由Agent测试"""

    @pytest.mark.asyncio
    async def test_classify_consultation(self, intent_router_agent):
        """分类咨询类意图"""
        result = await intent_router_agent.classify("理财产品A的收益率是多少？")
        assert isinstance(result, IntentResult)
        assert result.primary_intent == IntentCategory.CONSULTATION
        assert result.secondary_intent == "product_inquiry"
        assert result.confidence == 0.95
        assert result.suggested_agent == "knowledge_rag"
        assert "product" in result.entities

    @pytest.mark.asyncio
    async def test_classify_returns_entities(self, intent_router_agent):
        """意图分类返回关键实体"""
        result = await intent_router_agent.classify("我要退款")
        assert isinstance(result.entities, dict)
        # Mock返回预设值
        assert result.entities == {"product": "理财产品A"}

    @pytest.mark.asyncio
    async def test_classify_json_decode_fallback(self):
        """LLM返回非JSON时回退到unknown"""
        mock_llm = MagicMock()
        mock_msg = MagicMock()
        mock_msg.content = "这不是有效的JSON格式"
        mock_llm.ainvoke = AsyncMock(return_value=mock_msg)

        agent = IntentRouterAgent(mock_llm)
        result = await agent.classify("任意消息")

        assert result.primary_intent == IntentCategory.UNKNOWN
        assert result.confidence == 0.0
        assert result.suggested_agent == "knowledge_rag"

    @pytest.mark.asyncio
    async def test_process_as_graph_node(self, intent_router_agent):
        """作为Graph节点处理状态"""
        state = {
            "messages": [HumanMessage(content="查询产品信息")],
            "sub_results": {},
        }
        result = await intent_router_agent.process(state)
        assert result["intent"] == "knowledge_rag"
        assert "intent_router" in result["sub_results"]

    @pytest.mark.asyncio
    async def test_process_empty_messages(self, intent_router_agent):
        """空消息列表时返回原状态"""
        state = {"messages": [], "sub_results": {}}
        result = await intent_router_agent.process(state)
        assert result == state

    @pytest.mark.asyncio
    async def test_intent_category_enum_values(self):
        """验证IntentCategory枚举值"""
        assert IntentCategory.CONSULTATION.value == "consultation"
        assert IntentCategory.COMPLAINT.value == "complaint"
        assert IntentCategory.TRANSACTION.value == "transaction"
        assert IntentCategory.ACCOUNT.value == "account"
        assert IntentCategory.COMPLIANCE.value == "compliance"
        assert IntentCategory.UNKNOWN.value == "unknown"

    @pytest.mark.asyncio
    async def test_classify_with_partial_json(self):
        """LLM返回部分有效的JSON"""
        mock_llm = MagicMock()
        mock_msg = MagicMock()
        mock_msg.content = '{"primary_intent": "consultation", "suggested_agent": "knowledge_rag"}'
        mock_llm.ainvoke = AsyncMock(return_value=mock_msg)

        agent = IntentRouterAgent(mock_llm)
        result = await agent.classify("查询")
        assert result.primary_intent == IntentCategory.CONSULTATION
        assert result.secondary_intent == "unknown"  # 缺失字段用默认值


# ═══════════════════════════════════════════════════════════
# KnowledgeRAGAgent 测试
# ═══════════════════════════════════════════════════════════

class TestKnowledgeRAGAgent:
    """知识检索Agent测试"""

    @pytest.mark.asyncio
    async def test_rewrite_query(self, knowledge_rag_agent):
        """Query改写功能"""
        rewritten = await knowledge_rag_agent.rewrite_query("那个理财产品A一年能赚多少？")
        assert isinstance(rewritten, str)
        assert len(rewritten) > 0

    @pytest.mark.asyncio
    async def test_retrieve_documents(self, knowledge_rag_agent):
        """文档检索功能"""
        docs = await knowledge_rag_agent.retrieve_documents("理财产品收益率", top_k=3)
        assert isinstance(docs, list)
        # 有预设的文档
        assert len(docs) >= 1

    @pytest.mark.asyncio
    async def test_rerank_documents(self, knowledge_rag_agent):
        """文档重排序功能"""
        docs = [
            {"content": "不相关的文档A" * 10, "source": "a.md"},
            {"content": "理财产品收益率3.5%-5.2%", "source": "b.md"},
            {"content": "不相关的文档C" * 10, "source": "c.md"},
        ]
        reranked = await knowledge_rag_agent.rerank_documents("理财产品收益率", docs, top_k=2)
        # mock返回索引0,1
        assert len(reranked) >= 1

    @pytest.mark.asyncio
    async def test_rerank_empty_list(self, knowledge_rag_agent):
        """重排序空列表返回空"""
        result = await knowledge_rag_agent.rerank_documents("query", [], top_k=3)
        assert result == []

    @pytest.mark.asyncio
    async def test_rerank_can_explicitly_return_empty(self, long_term_memory):
        mock_llm = MagicMock()
        response = MagicMock()
        response.content = '{"indices":[]}'
        mock_llm.ainvoke = AsyncMock(return_value=response)
        agent = KnowledgeRAGAgent(mock_llm, long_term_memory)

        result = await agent.rerank_documents(
            "积分什么时候过期？",
            [{"content": "退款政策", "source": "refund.md"}],
        )

        assert result == []

    @pytest.mark.asyncio
    async def test_answerability_gate_accepts_explicit_support(self, long_term_memory):
        mock_llm = MagicMock()
        response = MagicMock()
        response.content = (
            '{"answerable":true,"confidence":0.92,'
            '"supporting_indices":[0],"reason":"明确给出退款时限"}'
        )
        mock_llm.ainvoke = AsyncMock(return_value=response)
        agent = KnowledgeRAGAgent(mock_llm, long_term_memory)

        decision = await agent.check_answerability(
            "退款多久到账？",
            [{"content": "退款将在3至5个工作日内到账", "source": "refund.md"}],
        )

        assert decision.answerable is True
        assert decision.supporting_indices == (0,)

    @pytest.mark.asyncio
    async def test_answerability_gate_rejects_missing_fact(self, long_term_memory):
        mock_llm = MagicMock()
        response = MagicMock()
        response.content = (
            '{"answerable":false,"confidence":0.97,'
            '"supporting_indices":[],"reason":"文档没有未成年人条件"}'
        )
        mock_llm.ainvoke = AsyncMock(return_value=response)
        agent = KnowledgeRAGAgent(mock_llm, long_term_memory)

        decision = await agent.check_answerability(
            "未成年人可以开户吗？",
            [{"content": "开户需要身份证和视频认证", "source": "account.md"}],
        )

        assert decision.answerable is False
        assert decision.supporting_indices == ()

    @pytest.mark.asyncio
    async def test_answerability_gate_fails_closed(self, long_term_memory):
        mock_llm = MagicMock()
        response = MagicMock()
        response.content = "not-json"
        mock_llm.ainvoke = AsyncMock(return_value=response)
        agent = KnowledgeRAGAgent(mock_llm, long_term_memory)

        decision = await agent.check_answerability(
            "任意问题",
            [{"content": "候选内容", "source": "candidate.md"}],
        )

        assert decision.answerable is False
        assert decision.reason == "invalid_gate_response"

    @pytest.mark.asyncio
    async def test_generate_answer_with_context(self, knowledge_rag_agent):
        """基于检索文档生成回答"""
        docs = [
            {"content": "理财产品A年化收益率3.5%-5.2%", "source": "faq.md"},
        ]
        answer = await knowledge_rag_agent.generate_answer("收益率是多少？", docs)
        assert isinstance(answer, str)
        assert len(answer) > 0
        assert "3.5%" in answer or "收益率" in answer

    @pytest.mark.asyncio
    async def test_generate_answer_no_documents(self, knowledge_rag_agent):
        """无检索文档时的回答"""
        answer = await knowledge_rag_agent.generate_answer("查询", [])
        assert "未找到" in answer or "暂无" in answer

    @pytest.mark.asyncio
    async def test_full_rag_process(self, knowledge_rag_agent):
        """完整RAG流程测试"""
        state = {
            "messages": [HumanMessage(content="理财产品A的收益率是多少？")],
            "sub_results": {},
        }
        result = await knowledge_rag_agent.process(state)
        assert "knowledge_rag" in result["sub_results"]
        assert isinstance(result["sub_results"]["knowledge_rag"], str)
        assert len(result["sub_results"]["knowledge_rag"]) > 0

    @pytest.mark.asyncio
    async def test_process_empty_messages(self, knowledge_rag_agent):
        """空消息列表返回原状态"""
        state = {"messages": [], "sub_results": {}}
        result = await knowledge_rag_agent.process(state)
        assert result == state

    def test_prefilter_combines_scores_and_limits_duplicate_chunks(
        self, knowledge_rag_agent
    ):
        knowledge_rag_agent.rerank_candidate_k = 3
        knowledge_rag_agent.max_chunks_per_document = 1
        documents = [
            {
                "content": "理财产品收益率说明第一部分",
                "source": "product.md",
                "score": 0.9,
                "metadata": {"document_id": "product"},
            },
            {
                "content": "理财产品收益率说明第二部分",
                "source": "product.md",
                "score": 0.89,
                "metadata": {"document_id": "product"},
            },
            {
                "content": "风险等级与理财收益有关",
                "source": "risk.md",
                "score": 0.8,
                "metadata": {"document_id": "risk"},
            },
        ]

        candidates = knowledge_rag_agent.prefilter_documents("理财收益率", documents)

        assert len(candidates) == 2
        assert {item["metadata"]["document_id"] for item in candidates} == {
            "product",
            "risk",
        }
        assert all("hybrid_score" in item for item in candidates)


# ═══════════════════════════════════════════════════════════
# TicketHandlerAgent 测试
# ═══════════════════════════════════════════════════════════

class TestTicketStore:
    """工单存储测试"""

    def test_create_ticket(self):
        """创建工单"""
        store = TicketStore()
        ticket = store.create("refund", "high", "退款申请", "用户申请退款", "U001")

        assert ticket["ticket_id"].startswith("TK-")
        assert ticket["type"] == "refund"
        assert ticket["priority"] == "high"
        assert ticket["status"] == "created"
        assert ticket["user_id"] == "U001"

    def test_query_existing_ticket(self):
        """查询已存在的工单"""
        store = TicketStore()
        ticket = store.create("claim", "medium", "理赔", "详情", "U002")
        result = store.query(ticket["ticket_id"])
        assert result is not None
        assert result["ticket_id"] == ticket["ticket_id"]

    def test_query_nonexistent_ticket(self):
        """查询不存在的工单返回None"""
        store = TicketStore()
        assert store.query("TK-NONEXISTENT") is None

    def test_query_by_user(self):
        """按用户ID查询工单"""
        store = TicketStore()
        store.create("refund", "high", "A", "d", "U001")
        store.create("claim", "low", "B", "d", "U001")
        store.create("general", "medium", "C", "d", "U002")

        u1_tickets = store.query_by_user("U001")
        assert len(u1_tickets) == 2

        u2_tickets = store.query_by_user("U002")
        assert len(u2_tickets) == 1

    def test_update_status(self):
        """更新工单状态"""
        store = TicketStore()
        ticket = store.create("refund", "high", "S", "D", "U001")
        updated = store.update_status(ticket["ticket_id"], "processing")
        assert updated["status"] == "processing"

    def test_update_status_nonexistent(self):
        """更新不存在工单的状态返回None"""
        store = TicketStore()
        assert store.update_status("TK-GHOST", "closed") is None

    def test_ticket_has_timestamps(self):
        """工单包含创建和更新时间戳"""
        store = TicketStore()
        ticket = store.create("general", "low", "S", "D", "U001")
        assert "created_at" in ticket
        assert "updated_at" in ticket


class TestTicketHandlerAgent:
    """工单处理Agent测试"""

    @pytest.mark.asyncio
    async def test_analyze_refund_request(self, ticket_handler_agent):
        """分析退款请求"""
        result = await ticket_handler_agent.analyze_request("我要退款，刚买的理财产品")
        assert result["action"] == "create"
        assert result["ticket_type"] == "refund"
        assert result["priority"] == "high"

    @pytest.mark.asyncio
    async def test_analyze_invalid_json_fallback(self):
        """分析返回非JSON时的回退逻辑"""
        mock_llm = MagicMock()
        mock_msg = MagicMock()
        mock_msg.content = "not json at all"
        mock_llm.ainvoke = AsyncMock(return_value=mock_msg)

        agent = TicketHandlerAgent(mock_llm)
        result = await agent.analyze_request("任意消息")
        assert result["action"] == "create"
        assert result["ticket_type"] == "general"
        assert result["priority"] == "medium"

    @pytest.mark.asyncio
    async def test_create_ticket(self, ticket_handler_agent):
        """创建工单"""
        ticket_info = {
            "action": "create",
            "ticket_type": "account_open",
            "priority": "medium",
            "summary": "用户申请开户",
            "details": "新用户注册申请开户",
        }
        result = await ticket_handler_agent.create_ticket(ticket_info, "U007")
        assert "工单已创建成功" in result
        assert "TK-" in result

    @pytest.mark.asyncio
    async def test_query_ticket_exists(self, ticket_handler_agent):
        """查询存在的工单"""
        ticket_info = {
            "ticket_type": "general",
            "priority": "low",
            "summary": "测试",
            "details": "测试",
        }
        create_result = await ticket_handler_agent.create_ticket(ticket_info, "U001")
        # 从创建结果中提取工单ID
        import re as _re
        ticket_id_match = _re.search(r"TK-[\d]+-[\w]+", create_result)
        ticket_id = ticket_id_match.group()

        query_result = await ticket_handler_agent.query_ticket(ticket_id)
        assert "工单查询结果" in query_result
        assert ticket_id in query_result

    @pytest.mark.asyncio
    async def test_query_ticket_not_found(self, ticket_handler_agent):
        """查询不存在的工单"""
        result = await ticket_handler_agent.query_ticket("TK-00000000-XXXXXX")
        assert "未找到" in result

    @pytest.mark.asyncio
    async def test_process_as_graph_node_create(self, ticket_handler_agent):
        """作为Graph节点处理 - 创建工单"""
        state = {
            "messages": [HumanMessage(content="我要退款")],
            "user_id": "U003",
            "sub_results": {},
        }
        result = await ticket_handler_agent.process(state)
        assert "ticket_handler" in result["sub_results"]
        assert "工单已创建成功" in result["sub_results"]["ticket_handler"]

    @pytest.mark.asyncio
    async def test_process_empty_messages(self, ticket_handler_agent):
        """空消息列表返回原状态"""
        state = {"messages": [], "user_id": "U001", "sub_results": {}}
        result = await ticket_handler_agent.process(state)
        assert result == state

    @pytest.mark.asyncio
    async def test_ticket_enum_values(self):
        """验证状态枚举值"""
        assert TicketStatus.CREATED.value == "created"
        assert TicketStatus.PROCESSING.value == "processing"
        assert TicketStatus.RESOLVED.value == "resolved"
        assert TicketPriority.LOW.value == "low"
        assert TicketPriority.URGENT.value == "urgent"


# ═══════════════════════════════════════════════════════════
# ComplianceCheckerAgent 测试
# ═══════════════════════════════════════════════════════════

class TestComplianceCheckerAgent:
    """合规审查Agent测试"""

    # ─── 规则引擎测试 ───

    @pytest.mark.asyncio
    async def test_rule_check_passes_clean_content(self, compliance_checker_agent):
        """规则检查：干净内容通过"""
        result = await compliance_checker_agent.rule_check("理财产品A的年化收益率为3.5%-5.2%。理财非存款，投资须谨慎。")
        assert result.passed is True
        assert result.risk_level == "low"
        assert result.violations == []

    @pytest.mark.asyncio
    async def test_rule_check_detects_forbidden_term(self, compliance_checker_agent):
        """规则检查：检测到违规金融用语"""
        result = await compliance_checker_agent.rule_check("我们的产品保证收益，稳赚不赔！")
        assert result.passed is False
        assert len(result.violations) >= 1
        assert any("保证收益" in v for v in result.violations)

    @pytest.mark.asyncio
    async def test_rule_check_detects_multiple_forbidden_terms(self, compliance_checker_agent):
        """规则检查：检测多个违规金融用语"""
        result = await compliance_checker_agent.rule_check(
            "保证收益！零风险！内部消息推荐的股票。"
        )
        assert len(result.violations) >= 3

    @pytest.mark.asyncio
    async def test_rule_check_detects_phone_number(self, compliance_checker_agent):
        """规则检查：检测手机号PII"""
        result = await compliance_checker_agent.rule_check("联系客服：13812345678")
        assert result.passed is False
        assert any("手机号" in v for v in result.violations)

    @pytest.mark.asyncio
    async def test_rule_check_detects_id_card(self, compliance_checker_agent):
        """规则检查：检测身份证号PII"""
        result = await compliance_checker_agent.rule_check("身份证号：110101199001011234")
        assert result.passed is False
        assert any("身份证号" in v for v in result.violations)

    @pytest.mark.asyncio
    async def test_rule_check_detects_email(self, compliance_checker_agent):
        """规则检查：检测邮箱PII"""
        result = await compliance_checker_agent.rule_check("邮箱：test@example.com")
        assert result.passed is False
        assert any("邮箱" in v for v in result.violations)

    @pytest.mark.asyncio
    async def test_rule_check_detects_bank_card(self, compliance_checker_agent):
        """规则检查：检测银行卡号PII"""
        result = await compliance_checker_agent.rule_check("银行卡：6222021234567890123")
        assert result.passed is False
        assert any("银行卡号" in v for v in result.violations)

    @pytest.mark.asyncio
    async def test_rule_check_risk_level_critical(self, compliance_checker_agent):
        """既有PII又有违规用语 -> critical风险等级"""
        result = await compliance_checker_agent.rule_check(
            "保证收益的产品！联系我13812345678"
        )
        assert result.risk_level == "critical"

    @pytest.mark.asyncio
    async def test_rule_check_risk_level_high_forbidden_only(self, compliance_checker_agent):
        """只有违规用语 -> high风险等级"""
        result = await compliance_checker_agent.rule_check("保证收益，稳赚不赔")
        assert result.risk_level == "high"

    # ─── PII脱敏测试 ───

    def test_mask_pii_phone(self, compliance_checker_agent):
        """PII脱敏：手机号"""
        masked = compliance_checker_agent._mask_pii("联系：13812345678")
        assert "13812345678" not in masked
        assert masked.startswith("联系：138*****678")

    def test_mask_pii_id_card(self, compliance_checker_agent):
        """PII脱敏：身份证号"""
        masked = compliance_checker_agent._mask_pii("身份证：110101199001011234")
        assert "110101199001011234" not in masked

    def test_mask_pii_email(self, compliance_checker_agent):
        """PII脱敏：邮箱"""
        masked = compliance_checker_agent._mask_pii("邮箱：test@example.com")
        assert "test@example.com" not in masked

    def test_mask_pii_no_pii_unchanged(self, compliance_checker_agent):
        """PII脱敏：无PII内容不变"""
        original = "这是一段没有敏感信息的正常文本。"
        masked = compliance_checker_agent._mask_pii(original)
        assert masked == original

    def test_mask_pii_multiple_types(self, compliance_checker_agent):
        """PII脱敏：同时包含多种PII"""
        text = "手机13812345678，邮箱test@example.com"
        masked = compliance_checker_agent._mask_pii(text)
        assert "13812345678" not in masked
        assert "test@example.com" not in masked

    def test_mask_pii_short_text(self, compliance_checker_agent):
        """PII脱敏：短文本（边界条件）"""
        # 4个字符的"敏感数据"
        masked = compliance_checker_agent._mask_pii("ab")
        assert len(masked) == 2

    # ─── LLM深度审查测试 ───

    @pytest.mark.asyncio
    async def test_llm_check_passes(self, compliance_checker_agent):
        """LLM审查：正常内容通过"""
        result = await compliance_checker_agent.llm_check("正常的客服回复内容")
        assert result.passed is True
        assert result.risk_level == "low"

    @pytest.mark.asyncio
    async def test_llm_check_json_decode_fallback(self):
        """LLM审查：返回非JSON时回退到通过"""
        mock_llm = MagicMock()
        mock_msg = MagicMock()
        mock_msg.content = "not json"
        mock_llm.ainvoke = AsyncMock(return_value=mock_msg)

        agent = ComplianceCheckerAgent(mock_llm)
        result = await agent.llm_check("任意内容")
        assert result.passed is True

    # ─── 两阶段完整审查测试 ───

    @pytest.mark.asyncio
    async def test_full_check_clean_content(self, compliance_checker_agent):
        """两阶段审查：干净内容全部通过"""
        result = await compliance_checker_agent.full_check("正常的客服回复，包含风险提示。理财非存款。")
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_full_check_high_risk_short_circuits(self):
        """两阶段审查：规则引擎检测到high/critical时短路，不调用LLM"""
        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock()
        mock_msg = MagicMock()
        mock_msg.content = "{}"
        mock_llm.ainvoke.return_value = mock_msg

        agent = ComplianceCheckerAgent(mock_llm)
        # 包含违规用语，规则引擎会检测到
        result = await agent.full_check("保证收益！零风险！")
        assert result.passed is False
        # 由于risk_level是high，不应调用LLM
        mock_llm.ainvoke.assert_not_called()

    @pytest.mark.asyncio
    async def test_full_check_rule_pass_then_llm_check(self):
        """两阶段审查：规则通过后继续LLM审查"""
        mock_llm = MagicMock()
        mock_msg = MagicMock()
        mock_msg.content = '{"passed": false, "risk_level": "medium", "violations": ["暗示性承诺"], "suggestions": ["修改措辞"]}'
        mock_llm.ainvoke = AsyncMock(return_value=mock_msg)

        agent = ComplianceCheckerAgent(mock_llm)
        # 干净文本，规则引擎会通过
        result = await agent.full_check("这是一段正常的文本。")
        assert result.passed is False  # LLM发现了问题
        assert "暗示性承诺" in result.violations
        mock_llm.ainvoke.assert_called_once()

    # ─── Graph节点处理测试 ───

    @pytest.mark.asyncio
    async def test_process_as_graph_node(self, compliance_checker_agent):
        """作为Graph节点处理状态"""
        state = {
            "sub_results": {
                "knowledge_rag": "这是知识检索的回复内容。",
                "ticket_handler": "工单已创建成功。",
            },
        }
        result = await compliance_checker_agent.process(state)
        assert "compliance_passed" in result
        assert "compliance" in result["sub_results"]

    @pytest.mark.asyncio
    async def test_process_empty_content(self, compliance_checker_agent):
        """空内容时默认通过合规"""
        state = {"sub_results": {}}
        result = await compliance_checker_agent.process(state)
        assert result["compliance_passed"] is True

    @pytest.mark.asyncio
    async def test_process_sanitizes_on_failure(self):
        """合规失败时对内容进行脱敏处理"""
        mock_llm = MagicMock()
        mock_msg = MagicMock()
        mock_msg.content = '{"passed": false, "risk_level": "high", "violations": ["PII泄露"], "suggestions": []}'
        mock_llm.ainvoke = AsyncMock(return_value=mock_msg)

        agent = ComplianceCheckerAgent(mock_llm)
        state = {
            "sub_results": {
                "knowledge_rag": "请联系客服13812345678获取帮助",
            },
        }
        result = await agent.process(state)
        assert result["compliance_passed"] is False
        # 内容应已被脱敏
        sanitized = result["sub_results"]["knowledge_rag"]
        assert "13812345678" not in sanitized

    # ─── 禁止词完整覆盖测试 ───

    @pytest.mark.asyncio
    async def test_all_forbidden_terms_detectable(self):
        """所有FORBIDDEN_TERMS中的词都可以被检测"""
        from agents.compliance_checker import FORBIDDEN_TERMS

        mock_llm = MagicMock()
        agent = ComplianceCheckerAgent(mock_llm)

        for term in FORBIDDEN_TERMS:
            content = f"这段话包含{term}这个词。"
            violations = agent._rule_based_check(content)
            assert any(term in v for v in violations), f"未能检测到禁止词: {term}"

    @pytest.mark.asyncio
    async def test_sensitive_patterns_regex(self):
        """SENSITIVE_PATTERNS正则有效性验证"""
        from agents.compliance_checker import SENSITIVE_PATTERNS

        test_cases = {
            "phone": [("13812345678", True), ("15987654321", True), ("1234", False), ("12345678901", False)],
            "id_card": [("110101199001011234", True), ("12345678901234567X", True), ("12345", False)],
            "bank_card": [("6222021234567890", True), ("1234567890123456789", True), ("12345", False)],
            "email": [("test@example.com", True), ("a@b.co", True), ("notanemail", False)],
        }

        for pii_type, cases in test_cases.items():
            pattern = SENSITIVE_PATTERNS[pii_type]
            for text, should_match in cases:
                match = bool(re.search(pattern, text))
                assert match == should_match, (
                    f"PII类型 {pii_type}: 文本'{text}' 应{'匹配' if should_match else '不匹配'}"
                )


class TestComplianceResult:
    """合规审查结果数据类测试"""

    def test_passed_result(self):
        """通过的合规结果"""
        result = ComplianceResult(passed=True, risk_level="low")
        assert result.passed is True
        assert result.violations == []
        assert result.suggestions == []
        assert result.sanitized_content == ""

    def test_failed_result_with_details(self):
        """失败的合规结果包含详细信息"""
        result = ComplianceResult(
            passed=False,
            risk_level="high",
            violations=["包含保证收益"],
            suggestions=["删除违规用语"],
            sanitized_content="脱敏后的内容",
        )
        assert result.passed is False
        assert len(result.violations) == 1
        assert len(result.suggestions) == 1
        assert result.sanitized_content == "脱敏后的内容"
