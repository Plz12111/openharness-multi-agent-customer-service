"""DashScope Qwen embeddings exposed through the local embeddings protocol."""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

import httpx


DEFAULT_QWEN_ENDPOINT = (
    "https://dashscope.aliyuncs.com/api/v1/services/embeddings/"
    "text-embedding/text-embedding"
)
DEFAULT_QUERY_INSTRUCTION = (
    "Given a Chinese user question, retrieve relevant passages that answer it."
)


class QwenAPIEmbeddings:
    """Call Qwen text embeddings without downloading model weights."""

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str = DEFAULT_QWEN_ENDPOINT,
        model: str = "text-embedding-v4",
        dimensions: int = 1024,
        batch_size: int = 10,
        timeout: float = 30.0,
        max_retries: int = 3,
        query_instruction: str = DEFAULT_QUERY_INSTRUCTION,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("DASHSCOPE_API_KEY is required for Qwen embeddings")
        parsed_endpoint = urlparse(endpoint)
        if parsed_endpoint.scheme != "https" or not parsed_endpoint.netloc:
            raise ValueError("QWEN_EMBEDDING_ENDPOINT must be an HTTPS URL")
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        if not 1 <= batch_size <= 10:
            raise ValueError("batch_size must be between 1 and 10")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must not be negative")

        self.endpoint = endpoint
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.query_instruction = query_instruction.strip()
        self.client = client or httpx.Client(
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
                "Content-Type": "application/json",
            },
        )
        endpoint_id = hashlib.sha256(endpoint.encode("utf-8")).hexdigest()[:12]
        instruction_id = hashlib.sha256(
            self.query_instruction.encode("utf-8")
        ).hexdigest()[:12]
        self.embedding_id = (
            f"qwen-api:{endpoint_id}:{model}:{dimensions}:dense-v1:"
            f"instruction-{instruction_id}"
        )

    @staticmethod
    def _normalize(vector: Sequence[float]) -> list[float]:
        values = [float(value) for value in vector]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Qwen API returned non-finite embedding values")
        norm = math.sqrt(sum(value * value for value in values))
        return values if norm == 0.0 else [value / norm for value in values]

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        try:
            body: Any = response.json()
        except ValueError:
            return response.text[:300]
        if isinstance(body, dict):
            error = body.get("error") if isinstance(body.get("error"), dict) else {}
            code = body.get("code") or error.get("code")
            message = body.get("message") or error.get("message")
            return f"{code or 'unknown'}: {message or 'unknown error'}"[:300]
        return str(body)[:300]

    def _request_batch(self, texts: list[str], *, text_type: str) -> list[list[float]]:
        parameters: dict[str, Any] = {
            "dimension": self.dimensions,
            "output_type": "dense",
            "text_type": text_type,
        }
        if text_type == "query" and self.query_instruction:
            parameters["instruct"] = self.query_instruction
        payload = {
            "model": self.model,
            "input": {"texts": texts},
            "parameters": parameters,
        }

        response: httpx.Response | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.post(self.endpoint, json=payload)
            except httpx.RequestError as exc:
                if attempt >= self.max_retries:
                    raise RuntimeError("Qwen embedding API request failed") from exc
            else:
                if response.status_code < 400:
                    break
                if response.status_code != 429 and response.status_code < 500:
                    break
                if attempt >= self.max_retries:
                    break
            time.sleep(min(0.5 * (2**attempt), 4.0))

        if response is None:
            raise RuntimeError("Qwen embedding API did not return a response")
        if response.status_code >= 400:
            raise RuntimeError(
                f"Qwen embedding API returned HTTP {response.status_code} "
                f"({self._error_detail(response)})"
            )

        try:
            items = response.json()["output"]["embeddings"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Qwen embedding API returned an invalid response") from exc
        if not isinstance(items, list) or len(items) != len(texts):
            raise ValueError("Qwen embedding API returned an unexpected result count")

        ordered = sorted(items, key=lambda item: int(item["text_index"]))
        vectors = [self._normalize(item["embedding"]) for item in ordered]
        if any(len(vector) != self.dimensions for vector in vectors):
            raise ValueError("Qwen embedding API returned an unexpected vector dimension")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [text.strip() for text in texts[start:start + self.batch_size]]
            vectors.extend(self._request_batch(batch, text_type="document"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._request_batch([text.strip()], text_type="query")[0]

    def close(self) -> None:
        self.client.close()
