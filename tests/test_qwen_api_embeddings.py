from __future__ import annotations

import json

import httpx
import pytest

from memory.qwen_api_embeddings import QwenAPIEmbeddings


def _response(vectors):
    return {
        "output": {
            "embeddings": [
                {"embedding": vector, "text_index": index}
                for index, vector in enumerate(vectors)
            ]
        },
        "usage": {"total_tokens": 8},
    }


def test_documents_and_queries_use_distinct_retrieval_types():
    requests = []

    def handler(request: httpx.Request):
        payload = json.loads(request.content)
        requests.append(payload)
        count = len(payload["input"]["texts"])
        return httpx.Response(200, json=_response([[3.0, 4.0]] * count))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embeddings = QwenAPIEmbeddings(
        api_key="test-key",
        endpoint="https://dashscope.test/embeddings",
        dimensions=2,
        client=client,
    )

    documents = embeddings.embed_documents(["退款规则", "开户流程"])
    query = embeddings.embed_query("如何退款？")

    assert documents == [[0.6, 0.8], [0.6, 0.8]]
    assert query == [0.6, 0.8]
    assert requests[0]["parameters"]["text_type"] == "document"
    assert "instruct" not in requests[0]["parameters"]
    assert requests[1]["parameters"]["text_type"] == "query"
    assert requests[1]["parameters"]["instruct"]


def test_invalid_vector_dimension_is_rejected():
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=_response([[1.0]]))
        )
    )
    embeddings = QwenAPIEmbeddings(
        api_key="test-key",
        endpoint="https://dashscope.test/embeddings",
        dimensions=2,
        client=client,
    )

    with pytest.raises(ValueError, match="unexpected vector dimension"):
        embeddings.embed_query("测试")
