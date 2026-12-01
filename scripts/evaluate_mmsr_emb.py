#!/usr/bin/env python3
"""Evaluate MMSR-Emb using the server's custom multimodal retrieval pipeline."""
from __future__ import annotations
import argparse
import gc
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import evaluate_requested_baselines as baseline
from evaluation.mmsr_model import Qwen3VLForEmbedding, build_processor, encode_items

class MMSREncoder(baseline.Encoder):
    def __init__(
        self,
        spec: baseline.ModelSpec,
        device: str,
        max_length: int,
        max_query_chars: int,
        max_document_chars: int,
    ):
        super().__init__(spec, device)
        self.max_length = max_length
        self.max_query_chars = max_query_chars
        self.max_document_chars = max_document_chars
        self.processor = build_processor(spec.model_path)
        self.model = Qwen3VLForEmbedding.from_pretrained(
            spec.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False
        self.model.to(device).eval()

    def encode(self, items: list[dict[str, Any]], is_query: bool) -> np.ndarray:
        instruction = baseline.QUERY_INSTRUCTION if is_query else baseline.DOCUMENT_INSTRUCTION
        max_chars = self.max_query_chars if is_query else self.max_document_chars
        bounded_items = []
        for item in items:
            bounded = dict(item)
            bounded["text"] = str(item.get("text", ""))[:max_chars]
            bounded_items.append(bounded)
        vectors = encode_items(
            self.model,
            self.processor,
            bounded_items,
            max_length=self.max_length,
            device=torch.device(self.device),
            instruction=instruction,
            input_template="chat",
            batch_size=self.spec.batch_size,
        )
        return F.normalize(vectors.float(), p=2, dim=-1).numpy()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--split", choices=["500", "mini"], default="500")
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-query-chars", type=int, default=2000)
    parser.add_argument("--max-document-chars", type=int, default=2500)
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--max-skills", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.set_defaults(datasets=["custom"], reranker_path=None, reranker_batch_size=4, reranker_max_length=4096)
    args = parser.parse_args()
    baseline.configure_data(args.data_dir, args.split)
    return args

def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for MMSR-Emb evaluation")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if min(
        args.max_length,
        args.max_query_chars,
        args.max_document_chars,
        args.reranker_batch_size,
        args.reranker_max_length,
    ) < 1:
        raise ValueError("length and character limits must be positive")
    if args.reranker_path is not None and not args.reranker_path.exists():
        raise FileNotFoundError(f"Reranker checkpoint does not exist: {args.reranker_path}")

    output_root = args.output_root / "mmsr_smoke" if args.smoke else args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    max_queries = args.max_queries or (1 if args.smoke else 0)
    max_skills = args.max_skills or (32 if args.smoke else 0)
    spec = baseline.ModelSpec(
        slug="mmsr_emb_correct",
        label="MMSR-Emb",
        kind="mmsr_qwen3vl",
        model_path=str(args.model_path),
        query_prefix=f"max_query_chars={args.max_query_chars}",
        document_prefix=f"max_document_chars={args.max_document_chars}",
        batch_size=args.batch_size,
    )

    baseline.write_json(
        output_root / "mmsr_run_manifest.json",
        {
            "model": spec.__dict__,
            "datasets": args.datasets,
            "max_queries": max_queries,
            "max_skills": max_skills,
            "max_length": args.max_length,
            "max_query_chars": args.max_query_chars,
            "max_document_chars": args.max_document_chars,
            "reranker_path": str(args.reranker_path) if args.reranker_path else "",
            "reranker_batch_size": args.reranker_batch_size,
            "reranker_max_length": args.reranker_max_length,
            "gpu": torch.cuda.get_device_name(0),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
    )

    failure_path = output_root / "failures/mmsr_emb_correct.json"
    try:
        encoder = MMSREncoder(
            spec,
            "cuda",
            args.max_length,
            args.max_query_chars,
            args.max_document_chars,
        )
        reranker = None
        bundles = []
        if "custom" in args.datasets:
            bundles.append(baseline.load_custom_bundle(multimodal=True))

        for bundle in bundles:
            limited = baseline.limit_bundle(bundle, max_queries, max_skills)
            baseline.log(
                f"running MMSR-Emb on {limited.name}/{limited.tier}: "
                f"queries={len(limited.queries)} corpus={len(limited.corpus)}"
            )
            summary = baseline.run_bundle(
                spec,
                encoder,
                limited,
                output_root,
                output_root / "embedding_cache",
                retrieval_k=20,
                reranker=reranker,
            )
            summary["dataset"]["multimodal_inputs"] = bool(limited.custom)
            summary["reranker"] = (
                {
                    "path": str(args.reranker_path),
                    "loss_type": "pairwise_bce",
                    "candidate_k": 20,
                    "batch_size": args.reranker_batch_size,
                    "max_length": args.reranker_max_length,
                }
                if args.reranker_path
                else None
            )
            result_dir = output_root / "results" / spec.slug / f"{limited.name}_{limited.tier}"
            baseline.write_json(result_dir / "summary.json", summary)
            baseline.update_summary_csv(output_root)
            baseline.log(
                f"complete MMSR-Emb {limited.name}/{limited.tier}: "
                f"Hit@1={summary['retrieval']['Hit@1']:.4f}"
            )
        failure_path.unlink(missing_ok=True)
    except Exception as exc:
        baseline.write_json(
            failure_path,
            {
                "status": "failed",
                "model": spec.__dict__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
        )
        raise
    finally:
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
