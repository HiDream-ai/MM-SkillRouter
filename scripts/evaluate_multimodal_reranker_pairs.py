#!/usr/bin/env python3
"""Run the server's OursReranker on cached top-20 MMSR-Emb candidates."""
from __future__ import annotations
import argparse
import gc
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import evaluate_requested_baselines as baseline
from evaluation.rerank_inputs import build_pair as build_ours_pair, build_messages as build_ours_messages
SOURCE_ROOT = None

@dataclass(frozen=True)
class RunSpec:
    slug: str
    label: str
    retriever_slug: str
    reranker_kind: str
    reranker_path: Path | None
    batch_size: int


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def source_dir(retriever_slug: str) -> Path:
    return SOURCE_ROOT / retriever_slug / "custom_multimodal_full"


def load_source(retriever_slug: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    directory = source_dir(retriever_slug)
    summary_path = directory / "summary.json"
    predictions_path = directory / "retrieval_predictions.jsonl"
    if not summary_path.is_file() or not predictions_path.is_file():
        raise FileNotFoundError(f"Missing cached retrieval outputs under {directory}")
    return json.loads(summary_path.read_text(encoding="utf-8")), read_jsonl(predictions_path)


class OursReranker:
    def __init__(self, path: Path, max_length: int):
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.process_vision_info = process_vision_info
        self.device = torch.device("cuda")
        self.max_length = max_length
        self.processor = AutoProcessor.from_pretrained(
            path, trust_remote_code=True, padding_side="left"
        )
        lm = Qwen3VLForConditionalGeneration.from_pretrained(
            path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).to(self.device)
        lm.eval()
        tokenizer = self.processor.tokenizer
        yes_id = tokenizer.convert_tokens_to_ids("yes")
        no_id = tokenizer.convert_tokens_to_ids("no")
        self.model = lm.model
        self.score_linear = torch.nn.Linear(lm.lm_head.weight.shape[1], 1, bias=False)
        with torch.no_grad():
            self.score_linear.weight[0].copy_(lm.lm_head.weight[yes_id] - lm.lm_head.weight[no_id])
        self.score_linear.to(device=self.device, dtype=self.model.dtype).eval()
        del lm
        self.args = SimpleNamespace(
            max_length=max_length,
            max_schema_chars=6000,
            max_query_chars=2000,
            rerank_instruction=(
                "Given a user task query, judge whether the skill document is "
                "relevant and useful for solving the task."
            ),
        )

    def _score_pairs(self, pairs: list[dict[str, Any]]) -> list[float]:
        messages = [build_ours_messages(pair, self.args) for pair in pairs]
        texts = [
            self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            + "<think>\n\n</think>\n\n"
            for message in messages
        ]
        try:
            vision_result = self.process_vision_info(
                messages,
                image_patch_size=16,
                return_video_kwargs=True,
                return_video_metadata=True,
            )
        except TypeError:
            vision_result = self.process_vision_info(
                messages,
                return_video_kwargs=True,
            )
        if len(vision_result) == 3:
            images, videos, video_kwargs = vision_result
        else:
            images, videos = vision_result
            video_kwargs = {}
        if not videos:
            videos = None
            video_kwargs = {}
        else:
            video_kwargs = {
                key: value
                for key, value in (video_kwargs or {}).items()
                if value is not None and value != []
            }
        inputs = self.processor(
            text=texts,
            images=images,
            videos=videos,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            **video_kwargs,
        )
        inputs = {
            key: value.to(self.device) if torch.is_tensor(value) else value
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state[:, -1]
            values = torch.sigmoid(self.score_linear(hidden)).squeeze(-1)
        return values.float().cpu().tolist()

    def score(
        self,
        query: dict[str, Any],
        documents: list[dict[str, Any]],
        batch_size: int,
    ) -> list[float]:
        row = {
            "query": query.get("text", ""),
            "query_image": query.get("image", ""),
        }
        pairs = [
            build_ours_pair(
                row,
                {
                    "retrieval_text": document.get("text", ""),
                    "image_overview": document.get("image", ""),
                },
                self.args,
            )
            for document in documents
        ]
        output: list[float] = []
        for start in range(0, len(pairs), batch_size):
            output.extend(self._score_pairs(pairs[start : start + batch_size]))
        return output


def run_spec(
    spec: RunSpec,
    output_root: Path,
    max_queries: int,
    max_length: int,
    resume: bool,
) -> None:
    source_summary, retrieval_rows = load_source(spec.retriever_slug)
    bundle = baseline.load_custom_bundle(multimodal=True)
    if max_queries:
        retrieval_rows = retrieval_rows[:max_queries]
    query_index = {query_id: index for index, query_id in enumerate(bundle.query_ids)}
    corpus_index = {skill_id: index for index, skill_id in enumerate(bundle.corpus_ids)}
    result_dir = output_root / "results" / spec.slug / "custom_multimodal_full"
    predictions_path = result_dir / "pipeline_predictions.jsonl"
    completed_rows = read_jsonl(predictions_path) if resume else []
    if not resume and predictions_path.exists():
        predictions_path.unlink()
    completed_by_id = {str(row["query_id"]): row for row in completed_rows}
    reranker = load_reranker(spec, max_length)
    started = time.time()
    for position, retrieval_row in enumerate(retrieval_rows, start=1):
        query_id = str(retrieval_row["query_id"])
        if query_id in completed_by_id:
            continue
        bundle_index = query_index[query_id]
        candidates = retrieval_row["topk"][:20]
        candidate_ids = [str(item["skill_id"]) for item in candidates]
        documents = [bundle.corpus_items[corpus_index[item_id]] for item_id in candidate_ids]
        values = reranker.score(bundle.query_items[bundle_index], documents, spec.batch_size)
        order = sorted(range(len(candidate_ids)), key=lambda index: values[index], reverse=True)
        ranked_ids = [candidate_ids[index] for index in order]
        row_metrics = baseline.metrics(
            ranked_ids,
            bundle.gold_ids[bundle_index],
            bundle.relevance[bundle_index],
        )
        row = {
            "query_id": query_id,
            "query_text": bundle.query_items[bundle_index]["text"],
            "gold_ids": sorted(bundle.gold_ids[bundle_index]),
            "topk": [
                {
                    "rank": rank + 1,
                    "skill_id": ranked_ids[rank],
                    "score": float(values[order[rank]]),
                }
                for rank in range(len(ranked_ids))
            ],
            "metrics": row_metrics,
        }
        append_jsonl(predictions_path, row)
        completed_by_id[query_id] = row
        if position == 1 or position % 10 == 0 or position == len(retrieval_rows):
            elapsed = time.time() - started
            log(f"{spec.label}: {position}/{len(retrieval_rows)} queries, elapsed={elapsed:.1f}s")
    ordered_rows = [completed_by_id[str(row["query_id"])] for row in retrieval_rows]
    baseline.write_jsonl(predictions_path, ordered_rows)
    retrieval_metrics = baseline.aggregate([row["metrics"] for row in retrieval_rows])
    pipeline_metrics = baseline.aggregate([row["metrics"] for row in ordered_rows])
    summary = {
        "status": "complete",
        "label": spec.label,
        "retriever_slug": spec.retriever_slug,
        "reranker_kind": spec.reranker_kind,
        "reranker_path": str(spec.reranker_path),
        "candidate_k": 20,
        "batch_size": spec.batch_size,
        "max_length": max_length,
        "dataset": {
            "name": "custom_multimodal",
            "tier": "full",
            "queries": len(ordered_rows),
            "corpus": source_summary["dataset"]["corpus"],
            "multimodal_inputs": True,
        },
        "retrieval": retrieval_metrics,
        "pipeline": pipeline_metrics,
        "source_summary": str(source_dir(spec.retriever_slug) / "summary.json"),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    baseline.write_json(result_dir / "summary.json", summary)
    log(
        f"complete {spec.label}: retrieval Hit@1={retrieval_metrics['Hit@1']:.4f}, "
        f"rerank Hit@1={pipeline_metrics['Hit@1']:.4f}"
    )


def load_reranker(spec, max_length):
    if not spec.reranker_path.is_dir():
        raise FileNotFoundError(spec.reranker_path)
    return OursReranker(spec.reranker_path, max_length)


def main():
    global SOURCE_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["500", "mini"], default="500")
    parser.add_argument("--source-root", type=Path, required=True, help="Retrieval output root containing results/")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.batch_size < 1 or args.max_length < 1 or args.max_queries < 0:
        raise ValueError("Invalid batch size, length, or query count")
    SOURCE_ROOT = args.source_root / "results"
    baseline.configure_data(args.data_dir, args.split)
    args.output_root.mkdir(parents=True, exist_ok=True)
    spec = RunSpec("ours", "MMSR-Emb x multimodal reranker", "mmsr_emb_correct", "ours", args.model_path, args.batch_size)
    run_spec(spec, args.output_root, args.max_queries, args.max_length, args.resume)


if __name__ == "__main__":
    main()
