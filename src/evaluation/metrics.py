from __future__ import annotations

import math


def hit_at_k(relevance: list[int], k: int) -> float:
    return 1.0 if any(relevance[:k]) else 0.0


def precision_at_k(relevance: list[int], k: int) -> float:
    if k == 0:
        return 0.0
    return sum(relevance[:k]) / k


def recall_at_k(relevance: list[int], k: int, n_relevant: int) -> float:
    if n_relevant == 0:
        return 0.0
    return sum(relevance[:k]) / n_relevant


def reciprocal_rank(relevance: list[int], k: int | None = None) -> float:
    window = relevance[:k] if k else relevance
    for i, r in enumerate(window, start=1):
        if r:
            return 1.0 / i
    return 0.0


def dcg_at_k(relevance: list[int], k: int) -> float:
    return sum(r / math.log2(i + 1) for i, r in enumerate(relevance[:k], start=1))


def ndcg_at_k(relevance: list[int], k: int, n_relevant: int) -> float:
    ideal = [1] * min(n_relevant, k)
    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    return dcg_at_k(relevance, k) / idcg


def evaluate_single(relevance: list[int], n_relevant: int, ks: list[int]) -> dict:
    out = {"mrr": reciprocal_rank(relevance)}
    for k in ks:
        out[f"hit@{k}"] = hit_at_k(relevance, k)
        out[f"precision@{k}"] = precision_at_k(relevance, k)
        out[f"recall@{k}"] = recall_at_k(relevance, k, n_relevant)
        out[f"ndcg@{k}"] = ndcg_at_k(relevance, k, n_relevant)
    return out
