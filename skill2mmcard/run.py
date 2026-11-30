from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

from .io_utils import ensure_dir, read_skill_files, save_json
from .local_qwen3 import LocalQwen3, Qwen3Config
from .parser import SkillParser, VisualPlanner
from .render import render_card
from .schema import SummaryBundle, SummaryImage


def build_text_summary(schema) -> str:
    parts = [
        f"{schema.skill_name}: {schema.visual_core}",
        "Main intents: " + "; ".join(schema.main_intents[:6]),
        "Inputs: " + ", ".join(schema.inputs[:10]),
        "Outputs: " + ", ".join(schema.outputs[:10]),
    ]
    return "\n".join(parts)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local Skill2MMCard: text/code skill -> five candidate summary cards without Qwen-Image backgrounds")
    p.add_argument("--skill-dir", required=True, help="Directory containing SKILL.md and code files")
    p.add_argument("--out-dir", required=True, help="Output directory")
    p.add_argument("--qwen3-path", default="Qwen/Qwen3.6-35B-A3B", help="Local path or HF id for Qwen3/Qwen3.6 model")
    p.add_argument("--qwen-image-path", default="Qwen/Qwen-Image", help="Kept for compatibility; ignored in no-background mode")
    p.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES value")
    p.add_argument("--qwen3-max-memory", default=None, help="Example: 76GiB for single A800 80GB")
    p.add_argument("--qwen3-loader", default="auto", choices=["auto", "image-text-to-text", "causal-lm"])
    p.add_argument("--qwen3-attn", default=None, help="Optional attention implementation, e.g. sdpa or flash_attention_2")
    p.add_argument("--qwen3-max-new-tokens", type=int, default=4096)
    p.add_argument("--skip-qwen-image", action="store_true", help="Kept for compatibility; always true in no-background mode")
    p.add_argument("--image-steps", type=int, default=30, help="Kept for compatibility; ignored in no-background mode")
    p.add_argument("--image-width", type=int, default=1344)
    p.add_argument("--image-height", type=int, default=768)
    p.add_argument("--image-seed", type=int, default=42, help="Kept for compatibility; ignored in no-background mode")
    p.add_argument("--image-cpu-offload", action="store_true", help="Kept for compatibility; ignored in no-background mode")
    p.add_argument("--reuse-schema", action="store_true", help="Reuse existing skill_schema.json and visual_plan.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    out_dir = ensure_dir(args.out_dir)
    schema_path = out_dir / "skill_schema.json"
    plan_path = out_dir / "visual_plan.json"

    from .schema import SkillSchema, VisualPlan
    from .io_utils import load_json

    if args.reuse_schema and schema_path.exists() and plan_path.exists():
        schema = SkillSchema.model_validate(load_json(schema_path))
        plan = VisualPlan.model_validate(load_json(plan_path))
    else:
        skill_files = read_skill_files(args.skill_dir)
        qwen3 = LocalQwen3(
            Qwen3Config(
                model_path=args.qwen3_path,
                max_new_tokens=args.qwen3_max_new_tokens,
                max_memory_gpu=args.qwen3_max_memory,
                loader=args.qwen3_loader,
                attn_implementation=args.qwen3_attn,
            )
        )
        try:
            if args.reuse_schema and schema_path.exists():
                print(f"[1/3] Reusing existing skill schema: {schema_path}", flush=True)
                schema = SkillSchema.model_validate(load_json(schema_path))
            else:
                print("[1/3] Parsing skill schema with local Qwen3...", flush=True)
                schema = SkillParser(qwen3).parse(skill_files)
                save_json(schema, schema_path)
                print(f"Saved: {schema_path}", flush=True)

            if args.reuse_schema and plan_path.exists():
                print(f"[2/3] Reusing existing visual plan: {plan_path}", flush=True)
                plan = VisualPlan.model_validate(load_json(plan_path))
            else:
                print("[2/3] Planning FIVE concise candidate images with local Qwen3...", flush=True)
                plan = VisualPlanner(qwen3).plan(schema)
                save_json(plan, plan_path)
                print(f"Saved: {plan_path}", flush=True)
                print(f"Candidate cards: {[c.card_id for c in plan.cards]}", flush=True)
        finally:
            qwen3.unload()

    print("[3/3] Rendering 5 candidate cards directly. Qwen-Image background generation is disabled.", flush=True)

    images: List[SummaryImage] = []
    for idx, card in enumerate(plan.cards):
        out_path = out_dir / f"{card.card_id}_skill_card.png"
        render_card(schema, card, out_path, background_path=None)
        images.append(
            SummaryImage(
                type=card.card_type,
                image_path=str(out_path),
                caption=f"{card.title}: {card.purpose}",
                retrieval_targets=card.retrieval_targets,
            )
        )
        print(f"Saved candidate [{idx + 1}/{len(plan.cards)}]: {out_path}", flush=True)

    bundle = SummaryBundle(
        skill_id=schema.skill_id,
        skill_name=schema.skill_name,
        text_summary=build_text_summary(schema),
        structured_schema_path=str(schema_path),
        visual_plan_path=str(plan_path),
        images=images,
        metadata={
            "qwen3_path": args.qwen3_path,
            "qwen_image_path": None,
            "single_gpu_sequential_loading": True,
            "qwen_image_used": False,
            "background_mode": "none",
            "qwen3_loader": args.qwen3_loader,
            "qwen3_attn": args.qwen3_attn,
            "candidate_image_count": len(images),
            "candidate_mode": "five_concise_retrieval_candidates_no_background",
        },
    )
    bundle_path = out_dir / "summary_bundle.json"
    save_json(bundle, bundle_path)
    print(f"Saved: {bundle_path}", flush=True)


if __name__ == "__main__":
    main()
