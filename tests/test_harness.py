"""Tests for the OpenHarness customer-service runtime."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import HumanMessage
from openharness.api.client import ApiMessageCompleteEvent, ApiTextDeltaEvent
from openharness.api.usage import UsageSnapshot
from openharness.engine.messages import ConversationMessage, TextBlock, ToolUseBlock

from agents.compliance_checker import ComplianceResult
from agents.harness import (
    AgentState,
    CustomerServiceHarness,
    HARNESS_SYSTEM_PROMPT,
    KnowledgeRAGTool,
    TicketHandlerTool,
    create_agent_harness,
)
from agents.supervisor import create_supervisor_graph
from memory.working_memory import WorkingMemory


class FakeApiClient:
    """Deterministic OpenHarness streaming client used by runtime tests."""

    def __init__(self, responses: list[ConversationMessage]) -> None:
        self.responses = list(responses)
        self.requests = []

    async def stream_message(self, request):
        self.requests.append(request)
        message = self.responses.pop(0)
        if message.text:
            yield ApiTextDeltaEvent(text=message.text)
        yield ApiMessageCompleteEvent(
            message=message,
            usage=UsageSnapshot(input_tokens=10, output_tokens=5),
            stop_reason="tool_use" if message.tool_uses else "end_turn",
        )


def tool_call(name: str, arguments: dict) -> ConversationMessage:
    return ConversationMessage(
        role="assistant",
        content=[ToolUseBlock(id=f"call-{name}", name=name, input=arguments)],
    )


def text_reply(content: str) -> ConversationMessage:
    return ConversationMessage(role="assistant", content=[TextBlock(text=content)])


def base_state(message: str = "理财产品A的收益率是多少？", session_id: str = "s1") -> AgentState:
    return {
        "messages": [HumanMessage(content=message)],
        "user_id": "U001",
        "session_id": session_id,
        "intent": "",
        "sub_results": {},
        "compliance_passed": True,
        "final_response": "",
        "current_agent": "",
        "retry_count": 0,
    }


def make_runtime(
    api_client: FakeApiClient,
    *,
    compliance_result: ComplianceResult | None = None,
) -> tuple[CustomerServiceHarness, MagicMock, MagicMock, MagicMock]:
    knowledge_agent = MagicMock()
    knowledge_agent.process = AsyncMock(return_value={
        "sub_results": {"knowledge_rag": "产品A年化收益率为3.5%-5.2%。"}
    })
    ticket_agent = MagicMock()
    ticket_agent.process = AsyncMock(return_value={
        "sub_results": {"ticket_handler": "工单已创建，工单号 TK-001。"}
    })
    compliance_agent = MagicMock()
    compliance_agent.full_check = AsyncMock(return_value=compliance_result or ComplianceResult(
        passed=True,
        risk_level="low",
        sanitized_content="最终客服回复",
    ))
    runtime = CustomerServiceHarness(
        api_client=api_client,
        model="test-model",
        knowledge_agent=knowledge_agent,
        ticket_agent=ticket_agent,
        compliance_agent=compliance_agent,
        working_memory=WorkingMemory(),
    )
    return runtime, knowledge_agent, ticket_agent, compliance_agent


class TestHarnessTools:
    def test_business_tools_are_registered(self):
        runtime, _, _, _ = make_runtime(FakeApiClient([text_reply("ok")]))
        assert {tool.name for tool in runtime.tool_registry.list_tools()} == {
            "knowledge_rag",
            "ticket_handler",
        }

    def test_tools_use_openharness_protocol(self):
        runtime, _, _, _ = make_runtime(FakeApiClient([text_reply("ok")]))
        assert isinstance(runtime.tool_registry.get("knowledge_rag"), KnowledgeRAGTool)
        assert isinstance(runtime.tool_registry.get("ticket_handler"), TicketHandlerTool)
        schemas = runtime.tool_registry.to_api_schema()
        assert {schema["name"] for schema in schemas} == {"knowledge_rag", "ticket_handler"}

    def test_only_business_tools_are_explicitly_allowed(self):
        runtime, _, _, _ = make_runtime(FakeApiClient([text_reply("ok")]))
        knowledge = runtime.tool_registry.get("knowledge_rag")
        parsed = knowledge.input_model(query="test")
        decision = runtime.permission_checker.evaluate(
            knowledge.name,
            is_read_only=knowledge.is_read_only(parsed),
        )
        assert decision.allowed is True


class TestCustomerServiceHarness:
    @pytest.mark.asyncio
    async def test_knowledge_tool_flow(self):
        client = FakeApiClient([
            tool_call("knowledge_rag", {"query": "产品A收益率"}),
            text_reply("最终客服回复"),
        ])
        runtime, knowledge_agent, ticket_agent, compliance_agent = make_runtime(client)

        result = await runtime.ainvoke(base_state())

        assert result["intent"] == "knowledge_rag"
        assert result["final_response"] == "最终客服回复"
        assert result["compliance_passed"] is True
        assert result["current_agent"] == "open_harness"
        knowledge_agent.process.assert_awaited_once()
        ticket_agent.process.assert_not_awaited()
        compliance_agent.full_check.assert_awaited_once_with("最终客服回复")
        assert len(client.requests) == 2

    @pytest.mark.asyncio
    async def test_ticket_tool_receives_request_identity(self):
        client = FakeApiClient([
            tool_call("ticket_handler", {"request": "申请退款"}),
            text_reply("退款工单已创建。"),
        ])
        runtime, _, ticket_agent, _ = make_runtime(client)

        result = await runtime.ainvoke(base_state("请帮我申请退款"))

        assert result["intent"] == "ticket_handler"
        tool_state = ticket_agent.process.await_args.args[0]
        assert tool_state["user_id"] == "U001"
        assert tool_state["session_id"] == "s1"
        assert tool_state["messages"][0].content == "申请退款"

    @pytest.mark.asyncio
    async def test_compliance_gate_blocks_unsafe_output(self):
        client = FakeApiClient([text_reply("保证收益，稳赚不赔。")])
        compliance = ComplianceResult(
            passed=False,
            risk_level="high",
            violations=["包含违规金融用语"],
            sanitized_content="",
        )
        runtime, _, _, _ = make_runtime(client, compliance_result=compliance)

        result = await runtime.ainvoke(base_state())

        assert result["compliance_passed"] is False
        assert "人工客服" in result["final_response"]
        assert result["sub_results"]["compliance"]["risk_level"] == "high"

    @pytest.mark.asyncio
    async def test_session_engine_preserves_conversation_history(self):
        client = FakeApiClient([text_reply("第一轮"), text_reply("第二轮")])
        runtime, _, _, _ = make_runtime(client)

        await runtime.ainvoke(base_state("第一问"))
        await runtime.ainvoke(base_state("第二问"))

        assert len(runtime._engines["s1"].messages) == 4
        assert [message.text for message in client.requests[1].messages] == [
            "第一问",
            "第一轮",
            "第二问",
            "第二轮",
        ]

    @pytest.mark.asyncio
    async def test_different_sessions_use_different_engines(self):
        client = FakeApiClient([text_reply("A"), text_reply("B")])
        runtime, _, _, _ = make_runtime(client)

        await runtime.ainvoke(base_state("A", session_id="a"))
        await runtime.ainvoke(base_state("B", session_id="b"))

        assert runtime._engines["a"] is not runtime._engines["b"]

    @pytest.mark.asyncio
    async def test_working_memory_tracks_harness_result(self):
        client = FakeApiClient([text_reply("ok")])
        runtime, _, _, _ = make_runtime(client)

        await runtime.ainvoke(base_state())

        context = runtime.working_memory.get_context("s1")
        assert context == {"last_intent": "knowledge_rag", "last_compliance_passed": True}

    @pytest.mark.asyncio
    async def test_empty_message_does_not_call_model(self):
        client = FakeApiClient([])
        runtime, _, _, compliance_agent = make_runtime(client)
        state = base_state()
        state["messages"] = []

        result = await runtime.ainvoke(state)

        assert "请输入" in result["final_response"]
        assert client.requests == []
        compliance_agent.full_check.assert_not_awaited()

    def test_clear_session(self):
        client = FakeApiClient([text_reply("ok")])
        runtime, _, _, _ = make_runtime(client)
        runtime._get_engine("s1")

        runtime.clear_session("s1")

        assert "s1" not in runtime._engines
        assert "s1" not in runtime._session_locks


class TestHarnessFactory:
    def test_factory_accepts_injected_model_clients(self, mock_llm_intent):
        client = FakeApiClient([text_reply("ok")])
        runtime = create_agent_harness(llm=mock_llm_intent, api_client=client, model="test")
        assert isinstance(runtime, CustomerServiceHarness)
        assert runtime.api_client is client
        assert runtime.model == "test"

    def test_legacy_factory_is_compatible(self, mock_llm_intent):
        client = FakeApiClient([text_reply("ok")])
        runtime = create_supervisor_graph(
            llm=mock_llm_intent,
            api_client=client,
            enable_checkpointing=False,
        )
        assert isinstance(runtime, CustomerServiceHarness)

    def test_unknown_factory_option_is_rejected(self, mock_llm_intent):
        with pytest.raises(TypeError, match="Unexpected harness options"):
            create_agent_harness(
                llm=mock_llm_intent,
                api_client=FakeApiClient([]),
                unknown_option=True,
            )


class TestHarnessPrompt:
    def test_prompt_names_business_tools_and_compliance_gate(self):
        assert "knowledge_rag" in HARNESS_SYSTEM_PROMPT
        assert "ticket_handler" in HARNESS_SYSTEM_PROMPT
        assert "合规" in HARNESS_SYSTEM_PROMPT
        assert "OpenHarness" in HARNESS_SYSTEM_PROMPT
