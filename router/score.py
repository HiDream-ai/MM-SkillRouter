"""Score one ranking per query against independently stored relevance judgments."""
import argparse
import json
from pathlib import Path
from .io import keyed


def score(data, split, predictions):
    gold = keyed(data / f"qrels-{split}.jsonl", "sample_index")
    pred = keyed(predictions, "sample_index")
    queries = keyed(data / f"queries-{split}.jsonl", "sample_index")
    if set(pred) != set(gold) or set(queries) != set(gold):
        raise ValueError("Prediction, query and qrels IDs must match exactly.")
    names = set(keyed(data / "skills.jsonl", "skill_name"))
    ranks = {"strict": [], "acceptable": []}
    for idx, target in gold.items():
        order = pred[idx]["ranked_skill_names"]
        if not isinstance(order, list) or len(order) < min(len(names), 50):
            raise ValueError(f"Query {idx}: supply at least min(50, pool size) predictions.")
        if len(order) != len(set(order)) or not set(order) <= names:
            raise ValueError(f"Query {idx}: repeated or unknown skill name.")
        for mode in ranks:
            relevant = set(target[f"{mode}_gold_skill_names"])
            if not relevant or not relevant <= names:
                raise ValueError(f"Invalid gold names for query {idx}")
            ranks[mode].append(next((i for i, s in enumerate(order, 1) if s in relevant), None))
    metrics = {}
    for mode, values in ranks.items():
        n = len(values)
        metrics[mode] = {"Hit@1":sum(r == 1 for r in values)/n,
                        "MRR@10":sum(1/r for r in values if r and r <= 10)/n,
                        **{f"R@{k}":sum(r is not None and r <= k for r in values)/n for k in (10,20,50)}}
    return {"queries":len(gold),"pool":len(names),**metrics}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", choices=["500","mini"], default="500")
    p.add_argument("--predictions", required=True)
    args = p.parse_args()
    print(json.dumps(score(args.data, args.split, args.predictions), indent=2))

