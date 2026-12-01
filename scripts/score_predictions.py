"""Recompute the server evaluation metrics for a saved retrieval or pipeline file."""
import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.metrics import metrics, aggregate


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def unique_rows(path, field):
    result = {}
    for row in read_rows(path):
        key = str(row[field])
        if key in result:
            raise ValueError(f"Duplicate {field}={key} in {path}")
        result[key] = row
    if not result:
        raise ValueError(f"Empty file: {path}")
    return result


def score(data, predictions, split, stage):
    queries = unique_rows(data / f"queries-{split}.jsonl", "sample_index")
    labels = unique_rows(data / f"qrels-{split}.jsonl", "sample_index")
    predicted = unique_rows(predictions, "query_id")
    if set(queries) != set(labels) or set(labels) != set(predicted):
        raise ValueError("Queries, qrels and predictions must have exactly the same IDs.")
    pool_path = data / "evaluation_skills.jsonl"
    names = set(unique_rows(pool_path, "skill_name")) if pool_path.exists() else None
    required = 50 if stage == "retrieval" else 20
    if names:
        required = min(required, len(names))
    collected = {"strict": [], "acceptable": []}
    for query_id, label in labels.items():
        ranked = [str(item["skill_id"]) for item in predicted[query_id]["topk"]]
        if len(ranked) < required or (stage == "pipeline" and len(ranked) > 20):
            raise ValueError(f"Query {query_id}: invalid ranking length for {stage}")
        if len(set(ranked)) != len(ranked) or (names and not set(ranked) <= names):
            raise ValueError(f"Query {query_id}: duplicate or unknown candidate")
        for mode in collected:
            gold = set(label[f"{mode}_gold_skill_names"])
            if not gold or (names and not gold <= names):
                raise ValueError(f"Invalid gold for query {query_id}")
            collected[mode].append(metrics(ranked, gold, None))
    return {"queries":len(labels), "stage":stage,
            **{mode:aggregate(values) for mode, values in collected.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--split", choices=["500", "mini"], default="500")
    parser.add_argument("--stage", choices=["retrieval", "pipeline"], required=True)
    args = parser.parse_args()
    print(json.dumps(score(args.data_dir, args.predictions, args.split, args.stage), indent=2))


if __name__ == "__main__":
    main()

