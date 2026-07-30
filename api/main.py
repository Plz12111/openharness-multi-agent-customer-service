"""
FastAPI入口 — 提供REST API + SSE流式响应
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agents.harness import create_agent_harness
from memory.working_memory import WorkingMemory
from memory.short_term import ShortTermMemory
from memory.long_term import LongTermMemory
from memory.qdrant_store import QdrantKnowledgeStore
from memory.qwen_api_embeddings import QwenAPIEmbeddings
from services.document_ingestion import DocumentIngestionService, DocumentValidationError
from tooling.mcp_server import MCPToolServer, create_default_tools
from tracing.otel_config import init_tracer, AgentMetrics

load_dotenv()
logger = logging.getLogger(__name__)


def _create_embeddings():
    provider = os.getenv("EMBEDDING_PROVIDER", "qwen").strip().lower()
    if provider == "local":
        return None, "local-feature-hashing-v1"
    if provider != "qwen":
        raise ValueError("EMBEDDING_PROVIDER must be 'qwen' or 'local'")

    embeddings = QwenAPIEmbeddings(
        api_key=os.getenv("DASHSCOPE_API_KEY", ""),
        endpoint=os.getenv(
            "QWEN_EMBEDDING_ENDPOINT",
            "https://dashscope.aliyuncs.com/api/v1/services/embeddings/"
            "text-embedding/text-embedding",
        ),
        model=os.getenv("EMBEDDING_MODEL", "text-embedding-v4"),
        dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "1024")),
        batch_size=int(os.getenv("QWEN_EMBEDDING_BATCH_SIZE", "10")),
        timeout=float(os.getenv("QWEN_EMBEDDING_TIMEOUT_SECONDS", "30")),
        max_retries=int(os.getenv("QWEN_EMBEDDING_MAX_RETRIES", "3")),
        query_instruction=os.getenv(
            "QWEN_EMBEDDING_QUERY_INSTRUCTION",
            "Given a Chinese user question, retrieve relevant passages that answer it.",
        ),
    )
    return embeddings, embeddings.embedding_id


embedding_provider, embedding_id = _create_embeddings()
working_memory = WorkingMemory()
short_term_memory = ShortTermMemory(redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"))


def _create_vector_store():
    store_type = os.getenv("VECTOR_STORE_TYPE", "qdrant").strip().lower()
    deployment_mode = os.getenv("DEPLOYMENT_MODE", "production").strip().lower()
    if deployment_mode not in {"production", "standalone"}:
        raise ValueError("DEPLOYMENT_MODE must be 'production' or 'standalone'")
    common = {
        "embedding_dim": int(os.getenv("EMBEDDING_DIMENSIONS", "1024")),
        "embedding_id": embedding_id,
        "score_threshold": float(os.getenv("RAG_SCORE_THRESHOLD", "0.40")),
        "chunk_size": int(os.getenv("RAG_CHUNK_SIZE", "400")),
        "chunk_overlap": int(os.getenv("RAG_CHUNK_OVERLAP", "60")),
    }
    def create_faiss():
        return LongTermMemory(
            index_path=os.getenv("FAISS_INDEX_PATH", "./vector_store/faiss_index"),
            embeddings=embedding_provider,
            **common,
        )

    def create_qdrant():
        if embedding_provider is None:
            raise ValueError("Qdrant requires EMBEDDING_PROVIDER=qwen")
        return QdrantKnowledgeStore(
            embeddings=embedding_provider,
            collection_name=os.getenv(
                "QDRANT_COLLECTION", "customer_service_knowledge_qwen_v4_1024"
            ),
            url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            api_key=os.getenv("QDRANT_API_KEY") or None,
            timeout=float(os.getenv("QDRANT_TIMEOUT_SECONDS", "10")),
            search_ef=int(os.getenv("QDRANT_SEARCH_EF", "128")),
            upsert_batch_size=int(os.getenv("QDRANT_UPSERT_BATCH_SIZE", "128")),
            shard_number=int(os.getenv("QDRANT_SHARD_NUMBER", "1")),
            replication_factor=int(os.getenv("QDRANT_REPLICATION_FACTOR", "1")),
            write_consistency_factor=int(
                os.getenv("QDRANT_WRITE_CONSISTENCY_FACTOR", "1")
            ),
            **common,
        )

    if store_type == "faiss":
        return create_faiss(), {
            "requested": "faiss",
            "active": "faiss",
            "deployment_mode": deployment_mode,
            "fallback": False,
            "fallback_reason": None,
        }
    if store_type != "qdrant":
        raise ValueError("VECTOR_STORE_TYPE must be 'faiss' or 'qdrant'")

    try:
        return create_qdrant(), {
            "requested": "qdrant",
            "active": "qdrant",
            "deployment_mode": deployment_mode,
            "fallback": False,
            "fallback_reason": None,
        }
    except Exception as exc:
        if deployment_mode != "standalone":
            raise
        if embedding_provider is None:
            fallback_reason = "semantic_embeddings_unavailable"
        elif isinstance(exc, (ConnectionError, TimeoutError)):
            fallback_reason = "qdrant_unavailable"
        else:
            fallback_reason = "qdrant_initialization_failed"
        logger.warning(
            "Qdrant unavailable in standalone mode; using FAISS (%s): %s",
            fallback_reason,
            exc,
        )
        return create_faiss(), {
            "requested": "qdrant",
            "active": "faiss",
            "deployment_mode": deployment_mode,
            "fallback": True,
            "fallback_reason": fallback_reason,
        }


long_term_memory, vector_store_status = _create_vector_store()
document_ingestion = DocumentIngestionService(
    long_term_memory,
    max_file_size=int(os.getenv("MAX_DOCUMENT_SIZE_MB", "20")) * 1024 * 1024,
    max_extracted_characters=int(
        os.getenv("MAX_DOCUMENT_EXTRACTED_CHARACTERS", "5000000")
    ),
    max_pages=int(os.getenv("MAX_DOCUMENT_PAGES", "500")),
    max_chunks=int(os.getenv("MAX_DOCUMENT_CHUNKS", "10000")),
)
mcp_server = create_default_tools(MCPToolServer())
metrics = AgentMetrics()
harness = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global harness

    init_tracer(
        service_name=os.getenv("OTEL_SERVICE_NAME", "smart-cs-multi-agent"),
        otlp_endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"),
    )

    harness = create_agent_harness(
        working_memory=working_memory,
        short_term_memory=short_term_memory,
        long_term_memory=long_term_memory,
    )

    await asyncio.to_thread(
        document_ingestion.ingest_directory,
        os.getenv("KNOWLEDGE_BASE_PATH", "./knowledge_base"),
        "public",
    )
    if long_term_memory.document_count == 0:
        demo_documents = {
            "product_faq.md": "我们的理财产品A年化收益率为3.5%-5.2%，投资期限为6个月至3年，最低投资金额10000元。注意：理财非存款，产品有风险，投资须谨慎。",
            "refund_policy.md": "退款政策：用户在购买后7天内可申请无理由退款，超过7天需提供合理原因。退款将在3-5个工作日内原路退回。",
            "account_guide.md": "开户流程：1.准备身份证原件 2.填写开户申请表 3.进行视频认证 4.设置交易密码 5.完成风险评估问卷。整个流程约需15-30分钟。",
        }
        for filename, content in demo_documents.items():
            await asyncio.to_thread(
                document_ingestion.ingest_bytes,
                filename=filename,
                data=content.encode("utf-8"),
                owner_id="public",
            )

    try:
        yield
    finally:
        await asyncio.to_thread(long_term_memory.save)


app = FastAPI(
    title="智能客服多Agent系统",
    description="基于OpenHarness编排的多Agent智能客服系统",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    user_id: str = "anonymous"
    session_id: str | None = None


class ChatResponse(BaseModel):
    response: str
    session_id: str
    intent: str
    compliance_passed: bool


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    content_type: str
    size_bytes: int
    chunk_count: int
    uploaded_at: str | None
    checksum: str | None


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """主聊天接口"""
    if harness is None:
        raise HTTPException(status_code=503, detail="系统初始化中")

    session_id = request.session_id or str(uuid.uuid4())

    await short_term_memory.add_message(session_id, "user", request.message)

    from langchain_core.messages import HumanMessage

    initial_state = {
        "messages": [HumanMessage(content=request.message)],
        "user_id": request.user_id,
        "session_id": session_id,
        "intent": "",
        "sub_results": {},
        "compliance_passed": True,
        "final_response": "",
        "current_agent": "",
        "retry_count": 0,
    }

    try:
        result = await harness.ainvoke(initial_state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")

    final_response = result.get("final_response", "系统处理异常，请稍后重试")

    await short_term_memory.add_message(session_id, "assistant", final_response)

    return ChatResponse(
        response=final_response,
        session_id=session_id,
        intent=result.get("intent", "unknown"),
        compliance_passed=result.get("compliance_passed", True),
    )


@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    """获取对话历史"""
    history = await short_term_memory.get_history(session_id)
    return {"session_id": session_id, "messages": history}


@app.post(
    "/api/knowledge/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_knowledge_document(
    file: UploadFile = File(...),
    user_id: str = Form(..., min_length=1, max_length=128),
):
    """Validate, parse, chunk and index one tenant-owned document."""
    try:
        result = await document_ingestion.ingest_upload(file, user_id)
        return DocumentResponse(**result.to_dict())
    except DocumentValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    finally:
        await file.close()


@app.get("/api/knowledge/documents", response_model=DocumentListResponse)
async def list_knowledge_documents(
    user_id: str = Query(..., min_length=1, max_length=128),
):
    """List documents owned by one tenant."""
    documents = await asyncio.to_thread(long_term_memory.list_documents, user_id)
    return DocumentListResponse(
        documents=[DocumentResponse(**document) for document in documents]
    )


@app.delete(
    "/api/knowledge/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_knowledge_document(
    document_id: str,
    user_id: str = Query(..., min_length=1, max_length=128),
):
    """Delete all chunks belonging to one tenant-owned document."""
    deleted = await asyncio.to_thread(
        long_term_memory.delete_document,
        document_id,
        user_id,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="文档不存在")
    return None


@app.get("/api/tools")
async def list_tools():
    """MCP工具发现接口"""
    return {"tools": mcp_server.list_tools()}


@app.post("/api/tools/call")
async def call_tool(request: dict):
    """MCP工具调用接口"""
    result = await mcp_server.call_tool(
        name=request.get("name", ""),
        arguments=request.get("arguments", {}),
    )
    return {
        "success": result.success,
        "result": result.result,
        "error": result.error,
        "duration_ms": result.duration_ms,
    }


@app.get("/api/metrics")
async def get_metrics():
    """获取系统指标"""
    return {
        "agent_metrics": metrics.get_summary(),
        "tool_call_log": mcp_server.get_call_log(last_n=20),
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "version": "2.0.0",
        "runtime": "openharness",
        "vector_store": vector_store_status,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=True,
    )
