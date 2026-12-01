from __future__ import annotations
import csv
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence
import numpy as np
import torch
import torch.nn.functional as F
from evaluation.metrics import metrics, aggregate

QUERY_INSTRUCTION = "Given a user task query, retrieve the most relevant skill definitions that are needed to solve the task."
DOCUMENT_INSTRUCTION = "Represent this skill definition for retrieval."
CUSTOM_QUERIES = None
CUSTOM_SKILLS = None
DATA_ROOT = None
SPLIT = "500"


def configure_data(directory, split="500"):
    global DATA_ROOT, CUSTOM_QUERIES, CUSTOM_SKILLS, SPLIT
    DATA_ROOT = directory.resolve()
    SPLIT = split
    CUSTOM_QUERIES = DATA_ROOT / f"queries-{split}.jsonl"
    CUSTOM_SKILLS = DATA_ROOT / "evaluation_skills.jsonl"


def local_image(value):
    if not value:
        return ""
    path = (DATA_ROOT / value).resolve()
    if not path.is_relative_to(DATA_ROOT) or not path.is_file():
        raise FileNotFoundError(f"Missing evaluation image: {value}")
    return str(path)

@dataclass(frozen=True)
class ModelSpec:
    slug: str
    label: str
    kind: str
    model_path: str
    query_prefix: str = ""
    document_prefix: str = ""
    batch_size: int = 8
    reranker_kind: str = ""
    reranker_path: str = ""
    reranker_batch_size: int = 8
    base_model_path: str = ""


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def clean_text(value: Any, max_chars: int = 0) -> str:
    text = " ".join(str(value or "").strip().split())
    return text[:max_chars] if max_chars and len(text) > max_chars else text


def skill_id(row: dict[str, Any]) -> str:
    return str(row.get("skill_id") or row.get("skill_name") or row.get("name") or row.get("id") or "")


def skill_retrieval_text(row: dict[str, Any], custom: bool) -> str:
    if custom and row.get("retrieval_text"):
        return clean_text(row["retrieval_text"], 4000)
    name = clean_text(row.get("name") or row.get("skill_name") or row.get("id"), 300)
    description = clean_text(row.get("description") or row.get("skill_description") or row.get("desc"), 1200)
    body = clean_text(row.get("body") or row.get("skill_body"), 12000)
    return " | ".join(part for part in (name, description, body) if part)


def reranker_document(row: dict[str, Any]) -> str:
    name = clean_text(row.get("name") or row.get("skill_name") or row.get("id"), 300)
    description = clean_text(row.get("description") or row.get("skill_description") or row.get("desc"), 1200)
    body = clean_text(row.get("body") or row.get("skill_body"), 16000)
    return " | ".join(part for part in (name, description, body) if part)


def existing_image(row: dict[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = str(row.get(key) or "").strip()
        if value and Path(value).is_file():
            return value
    return ""


def query_gold_ids(row: dict[str, Any]) -> set[str]:
    for key in ("strict_gold_skill_names", "acceptable_gold_skill_names", "gold_skill_names"):
        values = row.get(key)
        if isinstance(values, list) and values:
            return {str(value) for value in values if str(value).strip()}
    value = row.get("gold_skill_name") or row.get("skill_name") or row.get("skill_id")
    return {str(value)} if value else set()


@dataclass
class DatasetBundle:
    name: str
    tier: str
    queries: list[dict[str, Any]]
    corpus: list[dict[str, Any]]
    query_ids: list[str]
    corpus_ids: list[str]
    gold_ids: list[set[str]]
    relevance: list[dict[str, float] | None]
    query_items: list[dict[str, Any]]
    corpus_items: list[dict[str, Any]]
    custom: bool


def limit_bundle(bundle: DatasetBundle, max_queries: int, max_skills: int) -> DatasetBundle:
    if max_queries:
        indices = list(range(min(max_queries, len(bundle.queries))))
    else:
        indices = list(range(len(bundle.queries)))
    required = set().union(*(bundle.gold_ids[index] for index in indices)) if indices else set()
    if max_skills:
        corpus_indices = [i for i, item_id in enumerate(bundle.corpus_ids) if item_id in required]
        selected = set(corpus_indices)
        for i in range(len(bundle.corpus)):
            if len(corpus_indices) >= max(max_skills, len(required)):
                break
            if i not in selected:
                corpus_indices.append(i)
    else:
        corpus_indices = list(range(len(bundle.corpus)))
    corpus_id_set = {bundle.corpus_ids[i] for i in corpus_indices}
    return DatasetBundle(
        name=bundle.name,
        tier=bundle.tier,
        queries=[bundle.queries[i] for i in indices],
        corpus=[bundle.corpus[i] for i in corpus_indices],
        query_ids=[bundle.query_ids[i] for i in indices],
        corpus_ids=[bundle.corpus_ids[i] for i in corpus_indices],
        gold_ids=[bundle.gold_ids[i] & corpus_id_set for i in indices],
        relevance=[
            ({key: value for key, value in (bundle.relevance[i] or {}).items() if key in corpus_id_set} or None)
            for i in indices
        ],
        query_items=[bundle.query_items[i] for i in indices],
        corpus_items=[bundle.corpus_items[i] for i in corpus_indices],
        custom=bundle.custom,
    )


class Encoder:
    def __init__(self, spec: ModelSpec, device: str):
        self.spec = spec
        self.device = device

    def encode(self, items: list[dict[str, Any]], is_query: bool) -> np.ndarray:
        raise NotImplementedError


def cache_signature(spec: ModelSpec, bundle: DatasetBundle, role: str, items: list[dict[str, Any]]) -> str:
    source = CUSTOM_QUERIES if bundle.custom and role == "query" else CUSTOM_SKILLS if bundle.custom else TEXT_ROOT
    stat = source.stat()
    compact_items = [
        (
            bundle.query_ids[index] if role == "query" else bundle.corpus_ids[index],
            len(str(item.get("text", ""))),
            str(item.get("image", "")),
        )
        for index, item in enumerate(items)
    ]
    payload = {
        "version": 3,
        "model": spec.__dict__,
        "dataset": bundle.name,
        "tier": bundle.tier,
        "role": role,
        "source_mtime_ns": stat.st_mtime_ns,
        "source_size": stat.st_size,
        "items": compact_items,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def encode_cached(
    encoder: Encoder,
    spec: ModelSpec,
    bundle: DatasetBundle,
    role: str,
    items: list[dict[str, Any]],
    cache_root: Path,
) -> np.ndarray:
    signature = cache_signature(spec, bundle, role, items)
    base = cache_root / spec.slug / f"{bundle.name}_{bundle.tier}_{role}_{signature[:12]}"
    data_path = base.with_suffix(".npy")
    meta_path = base.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    completed = int(meta.get("completed", 0)) if meta.get("signature") == signature else 0
    if completed == len(items) and data_path.exists():
        log(f"cache hit {spec.label} {bundle.name}/{bundle.tier} {role}: {data_path}")
        return np.load(data_path, mmap_mode="r")

    data_path.parent.mkdir(parents=True, exist_ok=True)
    memmap: np.memmap | None = None
    if completed and data_path.exists():
        memmap = np.load(data_path, mmap_mode="r+")
        if memmap.shape[0] != len(items):
            completed = 0
            memmap = None
    if completed == 0 and role == "corpus" and not bundle.custom:
        for alternate_meta_path in sorted((cache_root / spec.slug).glob("skillrouter_text_*_corpus_*.json")):
            if alternate_meta_path == meta_path:
                continue
            alternate_meta = json.loads(alternate_meta_path.read_text(encoding="utf-8"))
            alternate_ids = alternate_meta.get("item_ids") or []
            alternate_data_path = Path(alternate_meta.get("data_path") or "")
            if (
                alternate_meta.get("completed") != alternate_meta.get("total")
                or not alternate_ids
                or not alternate_data_path.exists()
            ):
                continue
            current_ids = bundle.corpus_ids
            shared_prefix = 0
            for current_id, alternate_id in zip(current_ids, alternate_ids):
                if current_id != alternate_id:
                    break
                shared_prefix += 1
            if not shared_prefix:
                continue
            alternate_data = np.load(alternate_data_path, mmap_mode="r")
            memmap = np.lib.format.open_memmap(
                data_path, mode="w+", dtype=np.float16, shape=(len(items), alternate_data.shape[1])
            )
            memmap[:shared_prefix] = alternate_data[:shared_prefix]
            memmap.flush()
            completed = shared_prefix
            write_json(
                meta_path,
                {
                    "signature": signature,
                    "completed": completed,
                    "total": len(items),
                    "dimension": int(alternate_data.shape[1]),
                    "dtype": "float16",
                    "data_path": str(data_path),
                    "reused_from": str(alternate_data_path),
                },
            )
            log(
                f"reused {shared_prefix}/{len(items)} corpus embeddings for "
                f"{spec.label} {bundle.name}/{bundle.tier}"
            )
            break
    batch_size = spec.batch_size
    log(f"encoding {len(items) - completed}/{len(items)} {role} items for {spec.label}")
    checkpoint_size = max(batch_size * 100, batch_size)
    dimension = int(memmap.shape[1]) if memmap is not None else 0
    for window_start in range(completed, len(items), checkpoint_size):
        window_end = min(len(items), window_start + checkpoint_size)
        window_indices = list(range(window_start, window_end))
        if spec.kind == "text_st" and not bundle.custom:
            window_indices.sort(key=lambda index: len(str(items[index].get("text", ""))))
        for batch_start in range(0, len(window_indices), batch_size):
            batch_indices = window_indices[batch_start : batch_start + batch_size]
            vectors = encoder.encode(
                [items[index] for index in batch_indices], is_query=role == "query"
            )
            vectors = np.asarray(vectors, dtype=np.float16)
            if vectors.ndim != 2 or vectors.shape[0] != len(batch_indices):
                raise RuntimeError(
                    f"Unexpected embedding shape {vectors.shape} for indices "
                    f"{batch_indices[0]}:{batch_indices[-1]}"
                )
            if memmap is None:
                memmap = np.lib.format.open_memmap(
                    data_path, mode="w+", dtype=np.float16, shape=(len(items), vectors.shape[1])
                )
            memmap[batch_indices] = vectors
            dimension = int(vectors.shape[1])
        memmap.flush()
        completed = window_end
        meta_payload = {
            "signature": signature,
            "completed": completed,
            "total": len(items),
            "dimension": dimension,
            "dtype": "float16",
            "data_path": str(data_path),
        }
        if completed == len(items) and role == "corpus" and not bundle.custom:
            meta_payload["item_ids"] = bundle.corpus_ids
        write_json(meta_path, meta_payload)
        log(f"{spec.label} {bundle.name}/{bundle.tier} {role}: {completed}/{len(items)}")
    if memmap is None:
        raise RuntimeError("No embeddings were generated")
    return np.load(data_path, mmap_mode="r")


def rank_embeddings(query_embeddings: np.ndarray, corpus_embeddings: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    queries = torch.tensor(np.asarray(query_embeddings), dtype=torch.float32, device="cuda")
    corpus = torch.tensor(np.asarray(corpus_embeddings), dtype=torch.float32, device="cuda")
    queries = F.normalize(queries, p=2, dim=-1)
    corpus = F.normalize(corpus, p=2, dim=-1)
    scores = queries @ corpus.T
    top_scores, top_indices = torch.topk(scores, min(top_k, corpus.shape[0]), dim=1)
    return top_indices.cpu().numpy(), top_scores.cpu().numpy()


def run_bundle(
    spec: ModelSpec,
    encoder: Encoder,
    bundle: DatasetBundle,
    output_root: Path,
    cache_root: Path,
    retrieval_k: int,
    reranker: Any,
) -> dict[str, Any]:
    query_embeddings = encode_cached(encoder, spec, bundle, "query", bundle.query_items, cache_root)
    corpus_embeddings = encode_cached(encoder, spec, bundle, "corpus", bundle.corpus_items, cache_root)
    rank_k = max(50, retrieval_k)
    indices, scores = rank_embeddings(query_embeddings, corpus_embeddings, rank_k)
    retrieval_rows = []
    retrieval_metrics = []
    pipeline_rows = []
    pipeline_metrics = []
    for query_index, query_id in enumerate(bundle.query_ids):
        ranked_indices = indices[query_index].tolist()
        ranked_ids = [bundle.corpus_ids[index] for index in ranked_indices]
        row_metrics = metrics(ranked_ids, bundle.gold_ids[query_index], bundle.relevance[query_index])
        retrieval_metrics.append(row_metrics)
        retrieval_rows.append(
            {
                "query_id": query_id,
                "query_text": bundle.query_items[query_index]["text"],
                "gold_ids": sorted(bundle.gold_ids[query_index]),
                "topk": [
                    {"rank": rank + 1, "skill_id": ranked_ids[rank], "score": float(scores[query_index, rank])}
                    for rank in range(len(ranked_ids))
                ],
                "metrics": row_metrics,
            }
        )
        if reranker is not None:
            candidate_indices = ranked_indices[:retrieval_k]
            documents = [reranker_document(bundle.corpus[index]) for index in candidate_indices]
            raw_query = str(
                bundle.queries[query_index].get("query_text")
                or bundle.queries[query_index].get("instruction_text")
                or bundle.queries[query_index].get("query")
                or ""
            )
            rerank_scores = reranker.score(raw_query, documents, spec.reranker_batch_size)
            order = sorted(range(len(candidate_indices)), key=lambda index: rerank_scores[index], reverse=True)
            pipeline_ids = [bundle.corpus_ids[candidate_indices[index]] for index in order]
            row_pipeline_metrics = metrics(
                pipeline_ids, bundle.gold_ids[query_index], bundle.relevance[query_index]
            )
            pipeline_metrics.append(row_pipeline_metrics)
            pipeline_rows.append(
                {
                    "query_id": query_id,
                    "query_text": raw_query,
                    "gold_ids": sorted(bundle.gold_ids[query_index]),
                    "topk": [
                        {
                            "rank": rank + 1,
                            "skill_id": pipeline_ids[rank],
                            "score": float(rerank_scores[order[rank]]),
                        }
                        for rank in range(len(order))
                    ],
                    "metrics": row_pipeline_metrics,
                }
            )

    result_dir = output_root / "results" / spec.slug / f"{bundle.name}_{bundle.tier}"
    write_jsonl(result_dir / "retrieval_predictions.jsonl", retrieval_rows)
    if pipeline_rows:
        write_jsonl(result_dir / "pipeline_predictions.jsonl", pipeline_rows)
    summary = {
        "status": "complete",
        "model": spec.__dict__,
        "dataset": {
            "name": bundle.name,
            "tier": bundle.tier,
            "queries": len(bundle.queries),
            "corpus": len(bundle.corpus),
            "multimodal_inputs": spec.kind in {"multimodal_st", "qwen2vl_lora", "qwen2vl_full", "ops_mm"},
        },
        "retrieval": aggregate(retrieval_metrics),
        "pipeline": aggregate(pipeline_metrics) if pipeline_metrics else None,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    write_json(result_dir / "summary.json", summary)
    return summary


def update_summary_csv(output_root: Path) -> None:
    rows = []
    for path in sorted((output_root / "results").glob("*/*/summary.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "complete":
            continue
        for stage in ("retrieval", "pipeline"):
            values = payload.get(stage)
            if not values:
                continue
            rows.append(
                {
                    "model": payload["model"]["label"],
                    "model_slug": payload["model"]["slug"],
                    "dataset": payload["dataset"]["name"],
                    "tier": payload["dataset"]["tier"],
                    "stage": stage,
                    "queries": payload["dataset"]["queries"],
                    "corpus": payload["dataset"]["corpus"],
                    **values,
                }
            )
    if not rows:
        return
    path = output_root / "summary.csv"
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def load_custom_bundle(multimodal=True):
    queries = read_jsonl(CUSTOM_QUERIES)
    labels = read_jsonl(DATA_ROOT / f"qrels-{SPLIT}.jsonl")
    by_id = {str(row["sample_index"]): row for row in labels}
    query_ids = [str(row["sample_index"]) for row in queries]
    if len(by_id) != len(labels) or len(set(query_ids)) != len(queries) or set(by_id) != set(query_ids):
        raise ValueError("Query and qrels IDs must match exactly and be unique")
    queries = [{**row, **by_id[str(row["sample_index"])],
                "copied_image_path": local_image(row.get("image"))} for row in queries]
    corpus = read_jsonl(CUSTOM_SKILLS)
    corpus = [{**row, "image_overview": local_image(row["image_overview"])} for row in corpus]
    corpus_ids = [skill_id(row) for row in corpus]
    if len(set(corpus_ids)) != len(corpus_ids):
        raise ValueError("Duplicate skill names in evaluation pool")
    gold = [query_gold_ids(row) for row in queries]
    if any(not values or not values <= set(corpus_ids) for values in gold):
        raise ValueError("Gold skill missing from the evaluation pool")
    query_items = [{"text": clean_text(row["query_text"], 4000),
                    **({"image": row["copied_image_path"]} if row["copied_image_path"] and multimodal else {})}
                   for row in queries]
    corpus_items = [{"text": skill_retrieval_text(row, custom=True),
                     **({"image": row["image_overview"]} if multimodal else {})} for row in corpus]
    return DatasetBundle("custom_multimodal", "full", queries, corpus, query_ids, corpus_ids,
                         gold, [None] * len(queries), query_items, corpus_items, True)
