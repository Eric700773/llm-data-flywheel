"""CPU semantic retrieval, deterministic review, and optional DeepSeek review."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fastembed import TextEmbedding


_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_WORD_RE = re.compile(r"[a-z0-9_<>]+")
_OPERATION_GROUPS = {
    "add": {"add", "addition", "aggregate", "combining", "contributes", "increased", "more", "plus", "receives", "sum"},
    "subtract": {"away", "remain", "ships", "subtract", "subtraction"},
    "multiply": {"multiply", "product"},
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def token_jaccard(left: str, right: str) -> float:
    left_tokens = set(_WORD_RE.findall(left.lower()))
    right_tokens = set(_WORD_RE.findall(right.lower()))
    union = left_tokens | right_tokens
    return len(left_tokens & right_tokens) / len(union) if union else 0.0


def numeric_signature(text: str) -> tuple[str, ...]:
    return tuple(_NUMBER_RE.findall(text))


def operation_signature(text: str) -> tuple[str, ...]:
    tokens = set(_WORD_RE.findall(text.lower()))
    return tuple(sorted(name for name, words in _OPERATION_GROUPS.items() if tokens & words))


class EmbeddingCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute("CREATE TABLE IF NOT EXISTS embeddings (cache_key TEXT PRIMARY KEY, vector BLOB NOT NULL, dim INTEGER NOT NULL)")

    def get(self, cache_key: str):
        row = self.connection.execute("SELECT vector, dim FROM embeddings WHERE cache_key = ?", (cache_key,)).fetchone()
        if row is None:
            return None
        return np.frombuffer(row[0], dtype=np.float32, count=row[1]).copy()

    def put(self, cache_key: str, vector: np.ndarray):
        vector = np.asarray(vector, dtype=np.float32)
        self.connection.execute("INSERT OR REPLACE INTO embeddings(cache_key, vector, dim) VALUES (?, ?, ?)", (cache_key, vector.tobytes(), vector.size))
        self.connection.commit()

    def close(self):
        self.connection.close()


class FastembedRetriever:
    def __init__(
        self,
        model_name: str,
        cache_path: Path,
        batch_size: int = 128,
        threads: int = 1,
        specific_model_path: Path | None = None,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache = EmbeddingCache(cache_path)
        model_kwargs = {"specific_model_path": str(specific_model_path)} if specific_model_path else {}
        self.model = TextEmbedding(model_name=model_name, threads=threads, **model_kwargs)
        self.hits = 0
        self.misses = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[np.ndarray | None] = []
        missing_texts = []
        missing_indices = []
        for index, text in enumerate(texts):
            cache_key = f"{self.model_name}:{sha256_text(text)}"
            vector = self.cache.get(cache_key)
            vectors.append(vector)
            if vector is None:
                self.misses += 1
                missing_texts.append(text)
                missing_indices.append((index, cache_key))
            else:
                self.hits += 1
        if missing_texts:
            generated = list(self.model.embed(missing_texts, batch_size=self.batch_size))
            for (index, cache_key), vector in zip(missing_indices, generated):
                vector = np.asarray(vector, dtype=np.float32)
                self.cache.put(cache_key, vector)
                vectors[index] = vector
        return l2_normalize(np.stack(vectors).astype(np.float32))

    def top_k(self, query_embeddings: np.ndarray, benchmark_embeddings: np.ndarray, benchmark_ids: list[str], k: int):
        scores = query_embeddings @ benchmark_embeddings.T
        results = []
        for row in scores:
            order = sorted(range(len(benchmark_ids)), key=lambda idx: (-float(row[idx]), benchmark_ids[idx]))[:k]
            results.append([{"benchmark_id": benchmark_ids[idx], "score": float(row[idx]), "index": idx} for idx in order])
        return results

    def close(self):
        self.cache.close()


class LocalCalibratedVerifier:
    def __init__(self, cosine_threshold: float, token_jaccard_threshold: float):
        self.cosine_threshold = cosine_threshold
        self.token_jaccard_threshold = token_jaccard_threshold

    def review(self, prompt: str, benchmark: str, score: float) -> dict[str, Any]:
        jaccard = token_jaccard(prompt, benchmark)
        numbers_match = numeric_signature(prompt) == numeric_signature(benchmark)
        operations_match = operation_signature(prompt) == operation_signature(benchmark)
        equivalent = score >= self.cosine_threshold and jaccard >= self.token_jaccard_threshold and numbers_match and operations_match
        return {
            "verdict": "equivalent" if equivalent else "not_equivalent",
            "confidence": round(score, 6),
            "reason_code": "same_logic_signature" if equivalent else "signature_or_threshold_mismatch",
            "features": {
                "cosine": round(score, 6),
                "token_jaccard": round(jaccard, 6),
                "numbers_match": numbers_match,
                "operations_match": operations_match,
            },
        }


class DeepSeekReviewer:
    """Optional OpenAI-compatible reviewer with SQLite result caching."""

    def __init__(self, base_url: str, model: str, cache_path: Path, require_api: bool = False):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.require_api = require_api
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(cache_path)
        self.connection.execute("CREATE TABLE IF NOT EXISTS reviews (cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL)")

    def review(self, prompt: str, benchmark: str) -> dict[str, Any] | None:
        cache_key = sha256_text(f"v1\n{self.model}\n{prompt}\n{benchmark}")
        cached = self.connection.execute("SELECT payload FROM reviews WHERE cache_key = ?", (cache_key,)).fetchone()
        if cached:
            return json.loads(cached[0])
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            if self.require_api:
                raise RuntimeError("DEEPSEEK_API_KEY is required but not set")
            return None
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "Return JSON only: {\"verdict\":\"equivalent|not_equivalent|uncertain\",\"confidence\":0.0,\"reason_code\":\"same_task|same_logic|shared_topic_only|insufficient_evidence\"}. Decide whether two prompts ask the same task."},
                {"role": "user", "content": json.dumps({"prompt": prompt, "benchmark": benchmark})},
            ],
        }
        response = httpx.post(f"{self.base_url}/chat/completions", headers={"Authorization": f"Bearer {api_key}"}, json=payload, timeout=60.0)
        response.raise_for_status()
        result = json.loads(response.json()["choices"][0]["message"]["content"])
        self.connection.execute("INSERT OR REPLACE INTO reviews(cache_key, payload) VALUES (?, ?)", (cache_key, json.dumps(result, sort_keys=True)))
        self.connection.commit()
        return result

    def close(self):
        self.connection.close()
