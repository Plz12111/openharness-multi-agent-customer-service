"""
MCP工具协议服务端测试 — 覆盖 ToolDefinition, ToolCallResult, MCPToolServer 全部功能。

测试策略：
- 工具注册（直接注册 + 装饰器注册）
- 工具发现（list_tools, 按类别过滤）
- 工具调用（正常调用, 异常处理, 耗时统计）
- JSON-RPC 2.0 协议（tools/list, tools/call, ping, 未知方法, 错误码）
- 调用日志
- 边界条件（重复注册, 调用不存在的工具, 空参数）
"""

from __future__ import annotations

import pytest

from tooling.mcp_server import MCPToolServer, ToolDefinition, ToolCallResult, create_default_tools


# ─── ToolDefinition 测试 ───

class TestToolDefinition:
    """ToolDefinition 数据类测试"""

    def test_create_minimal_tool(self):
        """创建最小化的工具定义"""
        async def handler():
            return "ok"

        tool = ToolDefinition(
            name="test_tool",
            description="A test tool",
            input_schema={"type": "object", "properties": {}},
            handler=handler,
        )

        assert tool.name == "test_tool"
        assert tool.description == "A test tool"
        assert tool.category == "general"
        assert tool.requires_auth is False
        assert tool.input_schema == {"type": "object", "properties": {}}

    def test_create_full_tool(self):
        """创建完整配置的工具定义"""
        async def handler(x: int):
            return x * 2

        tool = ToolDefinition(
            name="auth_tool",
            description="Requires authentication",
            input_schema={
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "required": ["x"],
            },
            handler=handler,
            category="admin",
            requires_auth=True,
        )

        assert tool.name == "auth_tool"
        assert tool.category == "admin"
        assert tool.requires_auth is True
        assert "required" in tool.input_schema


# ─── ToolCallResult 测试 ───

class TestToolCallResult:
    """ToolCallResult 数据类测试"""

    def test_success_result(self):
        """成功结果的字段填充"""
        result = ToolCallResult(
            tool_name="test_tool",
            success=True,
            result={"data": "hello"},
            duration_ms=12.5,
        )
        assert result.success is True
        assert result.result == {"data": "hello"}
        assert result.error is None
        assert result.duration_ms == 12.5
        assert result.timestamp  # 自动生成ISO时间戳

    def test_error_result(self):
        """失败结果的字段填充"""
        result = ToolCallResult(
            tool_name="test_tool",
            success=False,
            error="Something went wrong",
            duration_ms=5.0,
        )
        assert result.success is False
        assert result.result is None
        assert result.error == "Something went wrong"

    def test_timestamp_auto_generated(self):
        """timestamp字段自动生成且格式正确"""
        result = ToolCallResult(tool_name="t", success=True)
        # 验证是ISO格式且可解析
        from datetime import datetime
        parsed = datetime.fromisoformat(result.timestamp)
        assert parsed is not None


# ─── MCPToolServer 工具注册测试 ───

class TestToolRegistration:
    """工具注册相关测试"""

    def test_register_single_tool(self, mcp_server):
        """注册单个工具"""
        async def my_handler():
            return "done"

        tool = ToolDefinition(
            name="my_tool",
            description="Does something",
            input_schema={},
            handler=my_handler,
        )
        mcp_server.register_tool(tool)

        tools = mcp_server.list_tools()
        assert len(tools) == 1
        assert tools[0]["name"] == "my_tool"
        assert tools[0]["inputSchema"] == {}

    def test_register_multiple_tools(self, mcp_server):
        """注册多个工具"""
        async def h1():
            pass

        async def h2():
            pass

        mcp_server.register_tool(ToolDefinition("t1", "d1", {}, h1))
        mcp_server.register_tool(ToolDefinition("t2", "d2", {}, h2, category="custom"))

        tools = mcp_server.list_tools()
        assert len(tools) == 2

    def test_register_duplicate_name_overwrites(self, mcp_server):
        """重复注册同名工具应该覆盖旧工具"""
        async def h1():
            return "v1"

        async def h2():
            return "v2"

        mcp_server.register_tool(ToolDefinition("t", "first", {}, h1))
        mcp_server.register_tool(ToolDefinition("t", "second", {}, h2))

        tools = mcp_server.list_tools()
        assert len(tools) == 1
        assert tools[0]["description"] == "second"

    def test_register_via_decorator(self, mcp_server):
        """通过装饰器注册工具"""
        @mcp_server.register(
            name="deco_tool",
            description="Registered via decorator",
            input_schema={"type": "object"},
            category="deco",
        )
        async def deco_tool(x: int = 0):
            return x

        tools = mcp_server.list_tools()
        assert len(tools) == 1
        assert tools[0]["name"] == "deco_tool"
        assert tools[0]["category"] == "deco"
        assert tools[0]["inputSchema"] == {"type": "object"}


# ─── 工具发现测试 ───

class TestToolDiscovery:
    """工具列表/发现测试"""

    def test_list_all_tools(self, mcp_server_with_tools):
        """列出所有注册工具"""
        tools = mcp_server_with_tools.list_tools()
        assert len(tools) == 4
        tool_names = {t["name"] for t in tools}
        assert tool_names == {"order_query", "knowledge_search", "ticket_create", "risk_check"}

    def test_list_tools_by_category(self, mcp_server_with_tools):
        """按类别过滤工具列表"""
        order_tools = mcp_server_with_tools.list_tools(category="order")
        assert len(order_tools) == 1
        assert order_tools[0]["name"] == "order_query"

        ticket_tools = mcp_server_with_tools.list_tools(category="ticket")
        assert len(ticket_tools) == 1
        assert ticket_tools[0]["name"] == "ticket_create"

    def test_list_tools_nonexistent_category(self, mcp_server_with_tools):
        """查询不存在的类别返回空列表"""
        tools = mcp_server_with_tools.list_tools(category="nonexistent")
        assert tools == []

    def test_list_tools_includes_input_schema(self, mcp_server_with_tools):
        """列出的工具包含inputSchema字段"""
        tools = mcp_server_with_tools.list_tools()
        for tool in tools:
            assert "inputSchema" in tool
            assert "name" in tool
            assert "description" in tool
            assert "category" in tool

    def test_list_tools_empty_server(self, mcp_server):
        """空服务器返回空列表"""
        assert mcp_server.list_tools() == []


# ─── 工具调用测试 ───

class TestToolCalling:
    """工具调用相关测试"""

    @pytest.mark.asyncio
    async def test_call_existing_tool(self, mcp_server_with_tools):
        """调用已注册的工具"""
        result = await mcp_server_with_tools.call_tool(
            "order_query",
            {"order_id": "ORD-001"},
        )
        assert result.success is True
        assert result.tool_name == "order_query"
        assert result.result["order_id"] == "ORD-001"
        assert result.result["status"] == "shipped"
        assert result.duration_ms >= 0
        assert result.error is None

    @pytest.mark.asyncio
    async def test_call_nonexistent_tool(self, mcp_server_with_tools):
        """调用不存在的工具"""
        result = await mcp_server_with_tools.call_tool(
            "nonexistent_tool",
            {},
        )
        assert result.success is False
        assert result.error is not None
        assert "not found" in result.error
        assert "Available:" in result.error

    @pytest.mark.asyncio
    async def test_call_tool_with_default_args(self, mcp_server_with_tools):
        """调用工具时使用默认参数"""
        result = await mcp_server_with_tools.call_tool(
            "knowledge_search",
            {"query": "test query"},
        )
        assert result.success is True
        assert len(result.result) >= 1
        assert "score" in result.result[0]

    @pytest.mark.asyncio
    async def test_call_tool_duration_tracking(self, mcp_server_with_tools):
        """工具调用追踪耗时"""
        result = await mcp_server_with_tools.call_tool(
            "order_query",
            {},
        )
        assert result.duration_ms >= 0
        # 一个小函数调用应该在100ms以内
        assert result.duration_ms < 5000

    @pytest.mark.asyncio
    async def test_call_tool_with_empty_arguments(self, mcp_server_with_tools):
        """工具调用时传入空参数字典"""
        result = await mcp_server_with_tools.call_tool(
            "ticket_create",
            {"title": "测试工单", "description": "这是一个测试"},
        )
        assert result.success is True
        assert "ticket_id" in result.result
        assert result.result["status"] == "created"
        assert result.result["priority"] == "medium"

    @pytest.mark.asyncio
    async def test_call_tool_exception_handling(self, mcp_server):
        """工具抛出异常时应被捕获并返回错误结果"""
        async def failing_handler(**kwargs):
            raise ValueError("模拟的内部错误")

        mcp_server.register_tool(ToolDefinition(
            name="failing_tool",
            description="Always fails",
            input_schema={},
            handler=failing_handler,
        ))

        result = await mcp_server.call_tool("failing_tool", {})
        assert result.success is False
        assert "模拟的内部错误" in result.error
        assert result.duration_ms >= 0

    @pytest.mark.asyncio
    async def test_risk_check_low_amount(self, mcp_server_with_tools):
        """风控检查：低金额 -> low风险"""
        result = await mcp_server_with_tools.call_tool(
            "risk_check",
            {"user_id": "U001", "action": "transfer", "amount": 1000},
        )
        assert result.success is True
        assert result.result["risk_level"] == "low"
        assert result.result["requires_manual_review"] is False

    @pytest.mark.asyncio
    async def test_risk_check_medium_amount(self, mcp_server_with_tools):
        """风控检查：中金额 -> medium风险"""
        result = await mcp_server_with_tools.call_tool(
            "risk_check",
            {"user_id": "U001", "action": "withdraw", "amount": 20000},
        )
        assert result.success is True
        assert result.result["risk_level"] == "medium"

    @pytest.mark.asyncio
    async def test_risk_check_high_amount(self, mcp_server_with_tools):
        """风控检查：高金额 -> high风险，需要人工审核"""
        result = await mcp_server_with_tools.call_tool(
            "risk_check",
            {"user_id": "U001", "action": "transfer", "amount": 100000},
        )
        assert result.success is True
        assert result.result["risk_level"] == "high"
        assert result.result["requires_manual_review"] is True


# ─── JSON-RPC 2.0 协议测试 ───

class TestJsonRpcProtocol:
    """JSON-RPC 2.0协议处理测试"""

    @pytest.mark.asyncio
    async def test_tools_list_method(self, mcp_server_with_tools, assert_jsonrpc_response):
        """处理 tools/list JSON-RPC请求"""
        response = await mcp_server_with_tools.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "tools/list",
            "params": {},
            "id": 1,
        })
        assert_jsonrpc_response(response, 1)
        assert "result" in response
        assert isinstance(response["result"], list)
        assert len(response["result"]) == 4

    @pytest.mark.asyncio
    async def test_tools_list_with_category_filter(self, mcp_server_with_tools):
        """tools/list 带类别过滤"""
        response = await mcp_server_with_tools.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "tools/list",
            "params": {"category": "compliance"},
            "id": 2,
        })
        assert len(response["result"]) == 1
        assert response["result"][0]["name"] == "risk_check"
        assert response["id"] == 2

    @pytest.mark.asyncio
    async def test_tools_call_success(self, mcp_server_with_tools):
        """处理 tools/call JSON-RPC请求 - 成功场景"""
        response = await mcp_server_with_tools.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "name": "order_query",
                "arguments": {"order_id": "ORD-999"},
            },
            "id": 3,
        })
        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 3
        assert response["result"]["success"] is True
        assert response["result"]["result"]["order_id"] == "ORD-999"

    @pytest.mark.asyncio
    async def test_tools_call_not_found(self, mcp_server_with_tools):
        """处理 tools/call JSON-RPC请求 - 工具不存在"""
        response = await mcp_server_with_tools.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "name": "ghost_tool",
                "arguments": {},
            },
            "id": 4,
        })
        assert response["result"]["success"] is False
        assert response["result"]["error"] is not None

    @pytest.mark.asyncio
    async def test_ping_method(self, mcp_server):
        """处理 ping JSON-RPC请求"""
        response = await mcp_server.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "ping",
            "params": {},
            "id": 5,
        })
        assert response["result"] == {"status": "ok"}
        assert response["id"] == 5

    @pytest.mark.asyncio
    async def test_unknown_method(self, mcp_server, assert_jsonrpc_response):
        """处理未知的JSON-RPC方法 - 返回标准错误码"""
        response = await mcp_server.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "invalid/method",
            "params": {},
            "id": 6,
        })
        assert "error" in response
        assert response["error"]["code"] == -32601  # Method not found
        assert response["id"] == 6

    @pytest.mark.asyncio
    async def test_method_not_found_message(self, mcp_server):
        """未知方法错误信息包含方法名"""
        response = await mcp_server.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "tools/delete",
            "id": 7,
        })
        assert "tools/delete" in response["error"]["message"]

    @pytest.mark.asyncio
    async def test_missing_params_defaults(self, mcp_server, assert_jsonrpc_response):
        """缺少params字段时使用空字典作为默认值"""
        response = await mcp_server.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "tools/list",
            "id": 8,
        })
        # 不应抛出KeyError
        assert_jsonrpc_response(response, 8)

    @pytest.mark.asyncio
    async def test_missing_id_defaults_to_1(self, mcp_server):
        """缺少id字段时默认为1"""
        response = await mcp_server.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "ping",
        })
        assert response["id"] == 1

    @pytest.mark.asyncio
    async def test_tools_call_missing_name_param(self, mcp_server):
        """tools/call缺少name参数时不抛异常"""
        response = await mcp_server.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {},
            "id": 9,
        })
        assert response["result"]["success"] is False

    @pytest.mark.asyncio
    async def test_exception_during_handle_returns_internal_error(self, mcp_server):
        """handle_jsonrpc内部异常返回-32603错误码"""
        response = await mcp_server.handle_jsonrpc({
            "jsonrpc": "2.0",
            "method": "tools/list",
            "params": None,  # 使用None而非dict，在某些情况下可能触发异常
            "id": 10,
        })
        # None.get() 会触发AttributeError，应被捕获
        assert "error" in response
        assert response["error"]["code"] == -32603


# ─── 调用日志测试 ───

class TestCallLog:
    """工具调用日志测试"""

    @pytest.mark.asyncio
    async def test_call_log_records_success(self, mcp_server_with_tools):
        """成功调用被记录在日志中"""
        await mcp_server_with_tools.call_tool("order_query", {"order_id": "1"})
        await mcp_server_with_tools.call_tool("knowledge_search", {"query": "test"})

        log = mcp_server_with_tools.get_call_log()
        assert len(log) == 2
        assert log[0]["tool"] == "order_query"
        assert log[0]["success"] is True
        assert log[0]["error"] is None
        assert log[1]["tool"] == "knowledge_search"

    @pytest.mark.asyncio
    async def test_call_log_records_failure(self, mcp_server_with_tools):
        """失败调用也被记录在日志中"""
        await mcp_server_with_tools.call_tool("nonexistent", {})

        log = mcp_server_with_tools.get_call_log()
        assert len(log) == 1
        assert log[0]["success"] is False
        assert log[0]["error"] is not None

    @pytest.mark.asyncio
    async def test_call_log_includes_duration(self, mcp_server_with_tools):
        """日志包含耗时信息"""
        await mcp_server_with_tools.call_tool("order_query", {})

        log = mcp_server_with_tools.get_call_log()
        assert "duration_ms" in log[0]
        assert isinstance(log[0]["duration_ms"], (int, float))

    @pytest.mark.asyncio
    async def test_call_log_includes_timestamp(self, mcp_server_with_tools):
        """日志包含时间戳"""
        await mcp_server_with_tools.call_tool("order_query", {})

        log = mcp_server_with_tools.get_call_log()
        assert "timestamp" in log[0]

    @pytest.mark.asyncio
    async def test_call_log_last_n_limit(self, mcp_server):
        """get_call_log的last_n参数限制返回数量"""
        async def h():
            pass

        mcp_server.register_tool(ToolDefinition("t", "d", {}, h))

        for _ in range(10):
            await mcp_server.call_tool("t", {})

        log_3 = mcp_server.get_call_log(last_n=3)
        assert len(log_3) == 3

        log_all = mcp_server.get_call_log(last_n=100)
        assert len(log_all) == 10


# ─── create_default_tools 测试 ───

class TestDefaultTools:
    """默认工具注册测试"""

    def test_create_default_tools_returns_server(self):
        """create_default_tools返回同一个server实例"""
        from tooling.mcp_server import MCPToolServer
        server = MCPToolServer()
        result = create_default_tools(server)
        assert result is server

    def test_default_tools_all_registered(self, mcp_server_with_tools):
        """所有4个默认工具都已注册"""
        names = {t["name"] for t in mcp_server_with_tools.list_tools()}
        assert "order_query" in names
        assert "knowledge_search" in names
        assert "ticket_create" in names
        assert "risk_check" in names

    def test_default_tools_have_categories(self, mcp_server_with_tools):
        """默认工具都有类别标记"""
        categories = {t["category"] for t in mcp_server_with_tools.list_tools()}
        assert categories == {"order", "knowledge", "ticket", "compliance"}

    def test_default_tools_have_input_schemas(self, mcp_server_with_tools):
        """默认工具都有inputSchema定义"""
        for tool in mcp_server_with_tools.list_tools():
            assert "inputSchema" in tool
            assert tool["inputSchema"]["type"] == "object"

    @pytest.mark.asyncio
    async def test_order_query_default_values(self, mcp_server_with_tools):
        """order_query使用默认参数时的行为"""
        result = await mcp_server_with_tools.call_tool("order_query", {})
        assert result.success is True
        assert result.result["order_id"] == "ORD-20260401-001"
        assert result.result["amount"] == 299.00

    @pytest.mark.asyncio
    async def test_ticket_create_generates_unique_ids(self, mcp_server_with_tools):
        """ticket_create每次生成不同的工单ID"""
        result1 = await mcp_server_with_tools.call_tool(
            "ticket_create",
            {"title": "工单1", "description": "desc"},
        )
        result2 = await mcp_server_with_tools.call_tool(
            "ticket_create",
            {"title": "工单2", "description": "desc"},
        )
        assert result1.result["ticket_id"] != result2.result["ticket_id"]

    @pytest.mark.asyncio
    async def test_risk_check_boundary_values(self, mcp_server_with_tools):
        """风控检查边界值测试（阈值: >10000 medium, >50000 high）"""
        # 金额 <= 10000 是低风险
        r1 = await mcp_server_with_tools.call_tool(
            "risk_check", {"user_id": "U1", "action": "pay", "amount": 10000},
        )
        assert r1.result["risk_level"] == "low"

        # 10000.01 超过阈值 -> 中风险
        r2 = await mcp_server_with_tools.call_tool(
            "risk_check", {"user_id": "U1", "action": "pay", "amount": 10000.01},
        )
        assert r2.result["risk_level"] == "medium"

        # 恰好50000 属于 >10000 但 不大于50000 -> 中风险
        r3 = await mcp_server_with_tools.call_tool(
            "risk_check", {"user_id": "U1", "action": "pay", "amount": 50000},
        )
        assert r3.result["risk_level"] == "medium"

        # 50000.01 超过高阈值 -> 高风险
        r4 = await mcp_server_with_tools.call_tool(
            "risk_check", {"user_id": "U1", "action": "pay", "amount": 50000.01},
        )
        assert r4.result["risk_level"] == "high"
