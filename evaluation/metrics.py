from __future__ import annotations
import numpy as np

def dcg(values: list[float], k: int) -> float:
    return sum(value / np.log2(index + 2) for index, value in enumerate(values[:k]))


def metrics(ranked: list[str], gold: set[str], graded: dict[str, float] | None) -> dict[str, float]:
    relevance = [float((graded or {}).get(item_id, item_id in gold)) for item_id in ranked]
    ideal_values = list((graded or {item_id: 1.0 for item_id in gold}).values())

    def ndcg(k: int) -> float:
        denominator = dcg(sorted(ideal_values, reverse=True), k)
        return dcg(relevance, k) / denominator if denominator else 0.0

    def hit(k: int) -> float:
        return float(bool(set(ranked[:k]) & gold))

    def recall(k: int) -> float:
        return len(set(ranked[:k]) & gold) / len(gold) if gold else 0.0

    reciprocal = next((1.0 / (index + 1) for index, item_id in enumerate(ranked[:10]) if item_id in gold), 0.0)
    return {
        "nDCG@1": ndcg(1),
        "nDCG@3": ndcg(3),
        "nDCG@10": ndcg(10),
        "Hit@1": hit(1),
        "Precision@3": len(set(ranked[:3]) & gold) / 3.0,
        "MRR@10": reciprocal,
        "Recall@10": recall(10),
        "Recall@20": recall(20),
        "Recall@50": recall(50),
        "FullCoverage@3": float(gold.issubset(set(ranked[:3]))),
        "FullCoverage@5": float(gold.issubset(set(ranked[:5]))),
        "FullCoverage@10": float(gold.issubset(set(ranked[:10]))),
    }


def aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = rows[0].keys() if rows else []
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}
