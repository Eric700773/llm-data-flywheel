"""ONNX GPT-2 proxy scoring for Superfiltering IFD."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


MODEL_REVISION = "bf2c7f02e0b826c60d03af341171bde20893da66"
MODEL_SHA256 = "419f6a0fe721ce9f41f35512347c58132b2e178310454231ca6ec04ff5029445"
TOKENIZER_SHA256 = "bf29bb3c27ce3d0ad5bcf3de258bd0e2a607c6f3154b0a0c7f1ffdee94a53ed9"
EOS_TOKEN_ID = 50256


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class IFDCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS scores "
            "(cache_key TEXT PRIMARY KEY, conditional_nll REAL NOT NULL, "
            "unconditional_nll REAL NOT NULL, ifd REAL NOT NULL, response_tokens INTEGER NOT NULL)"
        )

    def get(self, cache_key: str):
        row = self.connection.execute(
            "SELECT conditional_nll, unconditional_nll, ifd, response_tokens FROM scores WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        return {
            "conditional_nll": row[0],
            "unconditional_nll": row[1],
            "ifd": row[2],
            "response_tokens": row[3],
        }

    def put(self, cache_key: str, score: dict):
        self.connection.execute(
            "INSERT OR REPLACE INTO scores VALUES (?, ?, ?, ?, ?)",
            (
                cache_key,
                score["conditional_nll"],
                score["unconditional_nll"],
                score["ifd"],
                score["response_tokens"],
            ),
        )

    def commit(self):
        self.connection.commit()

    def close(self):
        self.connection.close()


class ONNXIFDScorer:
    def __init__(
        self,
        model_dir: Path,
        cache_path: Path,
        max_length: int = 256,
        batch_samples: int = 8,
        threads: int = 1,
    ):
        self.model_dir = model_dir
        self.max_length = max_length
        self.batch_samples = batch_samples
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_dir / "onnx" / "decoder_model_quantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.cache = IFDCache(cache_path)
        self.cache_hits = 0
        self.cache_misses = 0

    def _encode_pair(self, prompt: str, response: str):
        response_ids = self.tokenizer.encode(response, add_special_tokens=False).ids
        if not response_ids:
            response_ids = [EOS_TOKEN_ID]
        response_ids = response_ids[: self.max_length - 1]
        prefix_ids = self.tokenizer.encode(prompt + "\n\nAssistant:", add_special_tokens=False).ids
        prefix_budget = self.max_length - len(response_ids)
        prefix_ids = prefix_ids[-prefix_budget:]
        conditional = prefix_ids + response_ids
        conditional_start = len(prefix_ids)
        unconditional = [EOS_TOKEN_ID] + response_ids
        unconditional_start = 1
        return (conditional, conditional_start), (unconditional, unconditional_start), len(response_ids)

    @staticmethod
    def _sequence_nll(logits: np.ndarray, token_ids: list[int], response_start: int) -> float:
        target_positions = range(response_start, len(token_ids))
        losses = []
        for target_pos in target_positions:
            if target_pos == 0:
                continue
            row = logits[target_pos - 1].astype(np.float64, copy=False)
            target = token_ids[target_pos]
            maximum = float(np.max(row))
            logsumexp = maximum + math.log(float(np.exp(row - maximum).sum()))
            losses.append(logsumexp - float(row[target]))
        return float(np.mean(losses)) if losses else float("inf")

    def _score_uncached_batch(self, pairs: list[tuple[str, str]]):
        sequences = []
        metadata = []
        for prompt, response in pairs:
            conditional, unconditional, response_tokens = self._encode_pair(prompt, response)
            sequences.extend([conditional[0], unconditional[0]])
            metadata.append((conditional[1], unconditional[1], response_tokens))
        max_len = max(len(sequence) for sequence in sequences)
        input_ids = np.full((len(sequences), max_len), EOS_TOKEN_ID, dtype=np.int64)
        attention_mask = np.zeros((len(sequences), max_len), dtype=np.int64)
        for index, sequence in enumerate(sequences):
            input_ids[index, : len(sequence)] = sequence
            attention_mask[index, : len(sequence)] = 1
        logits = self.session.run(["logits"], {"input_ids": input_ids, "attention_mask": attention_mask})[0]
        scores = []
        for pair_index, (conditional_start, unconditional_start, response_tokens) in enumerate(metadata):
            conditional_ids = sequences[2 * pair_index]
            unconditional_ids = sequences[2 * pair_index + 1]
            conditional_nll = self._sequence_nll(
                logits[2 * pair_index, : len(conditional_ids)], conditional_ids, conditional_start
            )
            unconditional_nll = self._sequence_nll(
                logits[2 * pair_index + 1, : len(unconditional_ids)], unconditional_ids, unconditional_start
            )
            delta = max(-20.0, min(20.0, conditional_nll - unconditional_nll))
            scores.append(
                {
                    "conditional_nll": round(conditional_nll, 8),
                    "unconditional_nll": round(unconditional_nll, 8),
                    "ifd": round(math.exp(delta), 8),
                    "response_tokens": response_tokens,
                }
            )
        return scores

    def score(self, pairs: list[tuple[str, str]]):
        results = [None] * len(pairs)
        missing = []
        for index, (prompt, response) in enumerate(pairs):
            cache_key = f"{MODEL_REVISION}:{self.max_length}:{sha256_text(prompt)}:{sha256_text(response)}"
            cached = self.cache.get(cache_key)
            if cached is None:
                self.cache_misses += 1
                missing.append((index, cache_key, prompt, response))
            else:
                self.cache_hits += 1
                results[index] = cached
        for offset in range(0, len(missing), self.batch_samples):
            chunk = missing[offset : offset + self.batch_samples]
            scores = self._score_uncached_batch([(item[2], item[3]) for item in chunk])
            for (index, cache_key, _, _), score in zip(chunk, scores):
                results[index] = score
                self.cache.put(cache_key, score)
            self.cache.commit()
        return results

    def close(self):
        self.cache.close()
