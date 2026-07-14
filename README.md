# OpenHarness 多 Agent 客服系统

这是一个基于 [OpenHarness](https://github.com/HKUDS/OpenHarness) 的多 Agent 客服后端。OpenHarness 负责模型循环、工具注册、权限控制和会话上下文，业务层保留知识库问答、工单处理、合规审查、Memory、MCP 工具与 OpenTelemetry。

## 运行架构

一次 `/api/chat` 请求按以下顺序执行：

1. OpenHarness `QueryEngine` 根据请求选择一个业务工具。
2. `knowledge_rag` 或 `ticket_handler` 调用现有业务 Agent。
3. OpenHarness 基于工具结果生成最终回复。
4. 强制合规安全门检查最终回复；不合规内容不会直接返回。
5. API 保存短期对话记录并返回意图与合规状态。

同一个 `session_id` 会复用 OpenHarness 会话历史，并通过异步锁避免并发请求破坏上下文。

## 环境变量

至少需要配置：

```dotenv
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://your-openai-compatible-endpoint/v1
MODEL_NAME=deepseek-chat
```

Redis、FAISS 和 OpenTelemetry 仍使用原项目已有的环境变量。

## 本地运行

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000
```

启动前请编辑 `.env`，填入实际使用的模型 API Key、Base URL 和模型名称。

API 文档位于 `http://127.0.0.1:8000/docs`。

## 测试

```bash
.venv/bin/python -m pytest -q
```

`agents.supervisor.create_supervisor_graph` 作为旧调用方的兼容别名保留，新代码应使用 `agents.harness.create_agent_harness`。

## 开源许可

本项目基于 [MIT License](LICENSE) 开源。
