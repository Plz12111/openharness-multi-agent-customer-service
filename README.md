# OpenHarness 多 Agent 客服系统

这是一个基于 [OpenHarness](https://github.com/HKUDS/OpenHarness) 的多 Agent 客服后端。OpenHarness 负责模型循环、工具注册、权限控制和会话上下文，业务层保留知识库问答、工单处理、合规审查、Memory、MCP 工具与 OpenTelemetry。

## v2.0.0

本版本将知识库能力升级为面向生产部署的中文 RAG：

- 使用 DashScope Qwen `text-embedding-v4` API 生成 1024 维语义向量，无需下载本地 Embedding 模型。
- 默认使用 Qdrant 持久化向量，Docker Compose 同时提供 Qdrant 与 Redis；单机开发可在 Qdrant 不可用时回退到 FAISS。
- 支持 `.txt`、`.md`、`.pdf` 与 `.docx` 上传、解析、带章节和页码上下文的切块、批量向量化及按文档删除。
- 检索采用余弦相似度阈值 `0.40`、语义与词面融合、同源 chunk 去重、LLM 重排和 Answerability Gate；没有足够事实依据时会拒答而非强行引用。
- 文档 payload 按 `owner_id` 隔离，查询只允许召回公共文档和当前用户自己的文档。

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

生产部署还需要 DashScope Qwen Embedding API、Qdrant、Redis 和 OpenTelemetry 配置。

## RAG 配置

生产环境通过 DashScope API 调用 Qwen3 Embedding，并将向量写入 Qdrant，不下载
任何本地模型。默认使用 `text-embedding-v4`、1024 维 Dense Vector；该模型属于
Qwen3-Embedding 系列，对中文和多语言检索有良好支持。凭据只读取
`DASHSCOPE_API_KEY`，与 DeepSeek 聊天模型的密钥完全隔离。

文档向量化使用 `text_type=document`，查询向量化使用 `text_type=query` 并附加检索
任务说明。调用采用最多 10 条一批、超时和有限指数退避重试；API 返回向量会进行
维度、有限值和归一化校验。

`VECTOR_STORE_TYPE=qdrant` 启用生产向量库，支持 payload 索引、租户过滤、批量
upsert 和按文档删除。`VECTOR_STORE_TYPE=faiss` 是单进程开发后备，不适合多个
API 实例并发写入。离线开发还可以设置 `EMBEDDING_PROVIDER=local`，此时使用本地
特征哈希，不具备生产语义召回质量。

后端选择遵循以下规则：

- `DEPLOYMENT_MODE=production`：默认且必须使用 Qdrant，连接或 collection 配置
  异常时启动失败，禁止静默写入另一套向量库。
- `DEPLOYMENT_MODE=standalone`：先检查 Qdrant；Qdrant 或语义 Embedding 未配置时
  自动启用 FAISS。`GET /health` 会返回 `requested`、`active` 和回退原因。

摄取层支持 `.txt`、`.md`、`.pdf` 和 `.docx`，按 Markdown/Word 标题或 PDF
页建立语义段落，再按真实 token 预算切块。每个 chunk 会加入文件名、章节和页码
上下文，并保存 `owner_id`、`document_id`、校验和与 chunk 序号。

在线检索流程为：原问题与改写问题合并 → 语义召回 Top 20 → 0.40 余弦阈值过滤 →
词面分数融合 → 单文档 chunk 去重 → Answerability Gate → LLM JSON 重排 Top 3 →
上下文生成。Gate 只有在候选明确包含回答所需事实且置信度不低于 0.65 时才放行；
不可回答、响应格式异常或重排返回空索引时，系统直接进入无知识拒答路径。
查询只召回 `public` 和当前 `user_id` 的文档。

修改 Embedding 模型、维度、任务说明或服务地址后必须创建新 collection 或完整重建索引。
FAISS 使用本地 `.config.json` 校验；Qdrant 使用 collection metadata 校验。

### 文档 API

```text
POST   /api/knowledge/documents
GET    /api/knowledge/documents
DELETE /api/knowledge/documents/{document_id}
```

上传接口使用 `multipart/form-data`，字段为 `file` 和 `user_id`；列表和删除接口通过
查询参数接收 `user_id`。当前项目没有认证模块，生产环境必须由认证网关从可信身份
注入 `user_id`，不能直接信任公网客户端传入的值。

## 本地运行

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
docker compose up -d qdrant redis
.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000
```

启动前请编辑 `.env`，填入实际使用的聊天模型密钥和
`DASHSCOPE_API_KEY`。只做单机
离线开发时，可设置 `VECTOR_STORE_TYPE=faiss` 和 `EMBEDDING_PROVIDER=local`。

API 文档位于 `http://127.0.0.1:8000/docs`。

## 测试

```bash
.venv/bin/python -m pytest -q
```

`agents.supervisor.create_supervisor_graph` 作为旧调用方的兼容别名保留，新代码应使用 `agents.harness.create_agent_harness`。

## 开源许可

本项目基于 [MIT License](LICENSE) 开源。
