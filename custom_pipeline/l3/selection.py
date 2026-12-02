"""DEITA-style greedy selection and spectral diversity metrics."""

from __future__ import annotations

import hashlib
import math

import numpy as np


def content_id(record: dict) -> str:
    import json

    canonical = json.dumps(record, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def greedy_repr_filter(
    embeddings: np.ndarray,
    ordered_indices: list[int],
    max_cosine_similarity: float,
    target_size: int,
):
    selected = []
    max_similarity = np.full(len(embeddings), -1.0, dtype=np.float32)
    decisions = {}
    for index in ordered_indices:
        observed = float(max_similarity[index])
        keep = not selected or observed <= max_cosine_similarity
        decisions[index] = {
            "keep": keep,
            "max_similarity_to_previously_selected": round(observed, 8) if selected else None,
        }
        if not keep:
            continue
        selected.append(index)
        similarities = embeddings @ embeddings[index]
        np.maximum(max_similarity, similarities, out=max_similarity)
        if len(selected) >= target_size:
            break
    return selected, decisions


def vendi_score(embeddings: np.ndarray) -> dict:
    if len(embeddings) == 0:
        return {"score": 0.0, "spectral_entropy": 0.0, "rank": 0}
    matrix = np.asarray(embeddings, dtype=np.float64)
    covariance = (matrix.T @ matrix) / len(matrix)
    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    total = float(eigenvalues.sum())
    probabilities = eigenvalues / total if total else eigenvalues
    positive = probabilities[probabilities > 1e-15]
    entropy = -float(np.sum(positive * np.log(positive)))
    return {
        "score": round(math.exp(entropy), 8),
        "spectral_entropy": round(entropy, 8),
        "rank": int(len(positive)),
    }


def _deterministic_spherical_kmeans(embeddings: np.ndarray, partitions: int, iterations: int):
    matrix = np.asarray(embeddings, dtype=np.float32)
    n = len(matrix)
    k = min(partitions, n)
    if k == 0:
        return np.array([], dtype=np.int64)
    centroid_indices = [0]
    max_similarity = matrix @ matrix[0]
    for _ in range(1, k):
        next_index = int(np.argmin(max_similarity))
        centroid_indices.append(next_index)
        np.maximum(max_similarity, matrix @ matrix[next_index], out=max_similarity)
    centroids = matrix[centroid_indices].copy()
    assignments = np.zeros(n, dtype=np.int64)
    for _ in range(iterations):
        similarities = matrix @ centroids.T
        new_assignments = np.argmax(similarities, axis=1).astype(np.int64)
        if np.array_equal(assignments, new_assignments):
            assignments = new_assignments
            break
        assignments = new_assignments
        for cluster in range(k):
            members = matrix[assignments == cluster]
            if len(members) == 0:
                continue
            centroid = members.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm:
                centroids[cluster] = centroid / norm
    return assignments


def partition_entropy(embeddings: np.ndarray, partitions: int = 32, iterations: int = 20) -> dict:
    if len(embeddings) == 0:
        return {"entropy": 0.0, "normalized_entropy": 0.0, "effective_partitions": 0.0, "counts": []}
    assignments = _deterministic_spherical_kmeans(embeddings, partitions, iterations)
    counts = np.bincount(assignments, minlength=min(partitions, len(embeddings)))
    probabilities = counts[counts > 0].astype(np.float64) / len(assignments)
    entropy = -float(np.sum(probabilities * np.log(probabilities)))
    max_entropy = math.log(len(counts)) if len(counts) > 1 else 0.0
    return {
        "entropy": round(entropy, 8),
        "normalized_entropy": round(entropy / max_entropy, 8) if max_entropy else 0.0,
        "effective_partitions": round(math.exp(entropy), 8),
        "counts": counts.tolist(),
    }
