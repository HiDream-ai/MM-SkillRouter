from __future__ import annotations

import gc
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from pydantic import BaseModel, Field
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

from .io_utils import extract_json_object, load_json, save_json
from .schema import SkillSchema, SummaryBundle, SummaryImage, VisualPlan


@dataclass
class VerificationConfig:
    model_path: str = "Qwen/Qwen3-VL-32B-Instruct"
    max_new_tokens: int = 2048
    max_memory_gpu: Optional[str] = "76GiB"
    max_memory_cpu: Optional[str] = "96GiB"
    torch_dtype: str = "auto"
    device_map: str = "auto"
    attn_implementation: Optional[str] = None
    trust_remote_code: bool = False


class ImageVerification(BaseModel):
    image_path: str
    card_id: str = ""
    card_type: str = ""
    caption: str = ""
    observed_skill: str = ""
    visual_summary: str = ""
    detected_concepts: List[str] = Field(default_factory=list)
    matched_required_concepts: List[str] = Field(default_factory=list)
    missing_required_concepts: List[str] = Field(default_factory=list)
    unsupported_concepts: List[str] = Field(default_factory=list)
    ocr_text_correct: bool = False
    ocr_found_labels: List[str] = Field(default_factory=list)
    ocr_missing_labels: List[str] = Field(default_factory=list)
    positive_query_score: float = 0.0
    hard_negative_score: float = 0.0
    should_match_positive_queries: bool = False
    has_unsupported_capability: bool = False
    notes: str = ""
    raw_response: Dict[str, Any] = Field(default_factory=dict)
    scores: Dict[str, float] = Field(default_factory=dict)
    decision: str = "reject"
    reject_reasons: List[str] = Field(default_factory=list)


class SkillVerificationReport(BaseModel):
    skill_id: str
    skill_name: str
    source_dir: str
    source_bundle_path: str
    verified_bundle_path: str
    images: List[ImageVerification]
    selected_images: List[str]
    rejected_images: List[str]
    thresholds: Dict[str, float]
    metadata: Dict[str, Any] = Field(default_factory=dict)


def _first_model_device(model: torch.nn.Module) -> torch.device:
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _apply_chat_template(processor: Any, messages: Any, **kwargs: Any) -> str:
    try:
        return processor.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return processor.apply_chat_template(messages, **kwargs)


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _is_cuda_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text and ("cuda" in text or "cublas" in text or "cudnn" in text)


class LocalVisionVerifier:
    def __init__(self, cfg: VerificationConfig):
        self.cfg = cfg
        self.batch_size = max(1, _env_int("SKILL2MMCARD_VERIFY_BATCH_SIZE", 2))
        image_max_pixels = _env_int("SKILL2MMCARD_VERIFY_MAX_PIXELS", 1024 * 768)
        self.image_max_pixels = image_max_pixels if image_max_pixels > 0 else None
        common_kwargs: Dict[str, Any] = {
            "torch_dtype": cfg.torch_dtype,
            "device_map": cfg.device_map,
            "trust_remote_code": cfg.trust_remote_code,
            "low_cpu_mem_usage": True,
        }
        if cfg.attn_implementation:
            common_kwargs["attn_implementation"] = cfg.attn_implementation
        if cfg.max_memory_gpu:
            common_kwargs["max_memory"] = {0: cfg.max_memory_gpu, "cpu": cfg.max_memory_cpu or "96GiB"}

        self.processor = AutoProcessor.from_pretrained(cfg.model_path, trust_remote_code=cfg.trust_remote_code)
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=cfg.trust_remote_code)
        if getattr(self.tokenizer, "pad_token_id", None) is None and getattr(self.tokenizer, "eos_token", None):
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if hasattr(self.tokenizer, "padding_side"):
            self.tokenizer.padding_side = "left"
        if getattr(self.processor, "tokenizer", None) is not None:
            self.processor.tokenizer = self.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(cfg.model_path, **common_kwargs)
        self.model.eval()
        self.input_device = _first_model_device(self.model)

    def _image_content(self, image_path: str | Path) -> Dict[str, Any]:
        content: Dict[str, Any] = {"type": "image", "image": str(Path(image_path).resolve())}
        if self.image_max_pixels is not None:
            content["max_pixels"] = self.image_max_pixels
        return content

    def _messages(self, image_path: str | Path, prompt: str) -> List[Dict[str, Any]]:
        return [
            {
                "role": "system",
                "content": "You are a strict multimodal verifier for retrieval-oriented skill summary cards. Return JSON only.",
            },
            {
                "role": "user",
                "content": [
                    self._image_content(image_path),
                    {"type": "text", "text": prompt},
                ],
            },
        ]

    @torch.inference_mode()
    def verify_images(self, jobs: Sequence[Tuple[str | Path, str]]) -> List[str]:
        if not jobs:
            return []
        messages_batch = [self._messages(image_path, prompt) for image_path, prompt in jobs]
        texts = [
            _apply_chat_template(
                self.processor,
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for messages in messages_batch
        ]
        image_inputs, video_inputs = process_vision_info(messages_batch)
        inputs = self.processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.input_device)
        input_len = inputs["input_ids"].shape[-1]
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.cfg.max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=getattr(self.tokenizer, "pad_token_id", None) or self.tokenizer.eos_token_id,
        )
        generated = [output[input_len:] for output in outputs]
        return [text.strip() for text in self.tokenizer.batch_decode(generated, skip_special_tokens=True)]

    @torch.inference_mode()
    def verify_image(self, image_path: str | Path, prompt: str) -> str:
        return self.verify_images([(image_path, prompt)])[0]

    def unload(self) -> None:
        for attr in ["model", "processor", "tokenizer"]:
            if hasattr(self, attr):
                delattr(self, attr)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


def _clean_text(value: Any, max_len: int = 160) -> str:
    if value is None:
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip()
    if len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "..."
    return text


def _clean_list(value: Any, max_items: int = 24, max_len: int = 120) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple, set)):
        items = list(value)
    else:
        items = [value]
    out: List[str] = []
    seen = set()
    for item in items:
        text = _clean_text(item, max_len=max_len)
        if not text or text.lower() in {"none", "null", "unknown", "n/a", "..."}:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= max_items:
            break
    return out


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(text).lower())


def _bounded_float(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
    except Exception:
        return default
    if math.isnan(f) or math.isinf(f):
        return default
    if f > 1.0:
        f = f / 100.0 if f <= 100.0 else 1.0
    return max(0.0, min(1.0, f))


def _image_ok(path: Path) -> Tuple[bool, str]:
    if not path.exists():
        return False, "image missing"
    try:
        with Image.open(path) as im:
            width, height = im.size
            if width < 128 or height < 128:
                return False, f"image too small: {width}x{height}"
            return True, f"{width}x{height}"
    except Exception as exc:
        return False, f"cannot open image: {exc!r}"


def required_concepts_for_card(schema: SkillSchema, plan: Optional[VisualPlan], image: SummaryImage) -> List[str]:
    concepts: List[str] = []
    concepts.extend(schema.domain[:4])
    concepts.extend(schema.main_intents[:6])
    concepts.extend(schema.inputs[:6])
    concepts.extend(schema.outputs[:6])
    concepts.extend(schema.constraints[:4])
    concepts.extend(schema.error_modes[:3])
    concepts.extend(image.retrieval_targets[:6])
    if plan is not None:
        img_name = Path(image.image_path).name
        for card in plan.cards:
            if card.card_id in img_name:
                concepts.extend(card.must_show[:8])
                concepts.extend(card.exact_text_overlays[:8])
                break
    return _clean_list(concepts, max_items=30)


def expected_labels_for_card(plan: Optional[VisualPlan], image: SummaryImage) -> List[str]:
    if plan is None:
        return _clean_list(image.retrieval_targets, max_items=8)
    img_name = Path(image.image_path).name
    for card in plan.cards:
        if card.card_id in img_name:
            return _clean_list([card.title, card.subtitle] + card.exact_text_overlays, max_items=12)
    return _clean_list(image.retrieval_targets, max_items=8)


def hard_negative_concepts(schema: SkillSchema, plan: Optional[VisualPlan], image: SummaryImage) -> List[str]:
    negatives: List[str] = []
    negatives.extend(schema.negative_intents[:10])
    if plan is not None:
        img_name = Path(image.image_path).name
        for card in plan.cards:
            if card.card_id in img_name:
                negatives.extend(card.avoid_showing[:10])
                break
    return _clean_list(negatives, max_items=16)


def build_verification_prompt(
    schema: SkillSchema,
    required: List[str],
    labels: List[str],
    hard_negatives: List[str],
    image: SummaryImage,
) -> str:
    positive_queries = _clean_list(schema.trigger_queries + schema.main_intents + image.retrieval_targets, max_items=16)
    schema_brief = {
        "skill_id": schema.skill_id,
        "skill_name": schema.skill_name,
        "domain": schema.domain,
        "main_intents": schema.main_intents,
        "inputs": schema.inputs,
        "outputs": schema.outputs,
        "constraints": schema.constraints,
        "error_modes": schema.error_modes,
        "negative_intents": schema.negative_intents,
        "visual_core": schema.visual_core,
    }
    return f"""
Look at the provided skill summary card image and verify whether it faithfully represents the skill schema for retrieval.

Return exactly one JSON object. Do not include markdown, reasoning, or code fences.

Skill schema:
{json.dumps(schema_brief, ensure_ascii=False, indent=2)}

Candidate image metadata:
{json.dumps({'caption': image.caption, 'retrieval_targets': image.retrieval_targets}, ensure_ascii=False, indent=2)}

Required concepts that should be visible or clearly implied:
{json.dumps(required, ensure_ascii=False, indent=2)}

Expected rendered text labels. Check OCR/readability against these labels:
{json.dumps(labels, ensure_ascii=False, indent=2)}

Hard negative or unsupported concepts. The image should NOT imply these:
{json.dumps(hard_negatives, ensure_ascii=False, indent=2)}

Positive retrieval queries that should match this card:
{json.dumps(positive_queries, ensure_ascii=False, indent=2)}

Return this JSON schema:
{{
  "observed_skill": "what skill the image appears to describe",
  "visual_summary": "one sentence summary of the visible diagram/card",
  "detected_concepts": ["concepts actually visible or strongly implied"],
  "matched_required_concepts": ["items copied from Required concepts that are represented"],
  "missing_required_concepts": ["items copied from Required concepts that are absent"],
  "unsupported_concepts": ["unsupported or hard-negative concepts the image implies"],
  "ocr_text_correct": true,
  "ocr_found_labels": ["expected labels that are readable"],
  "ocr_missing_labels": ["expected labels that are missing or unreadable"],
  "positive_query_score": 0.0,
  "hard_negative_score": 0.0,
  "should_match_positive_queries": true,
  "has_unsupported_capability": false,
  "notes": "short factual note"
}}

Scoring rules:
- positive_query_score is 0-1: whether the image should retrieve for the positive queries.
- hard_negative_score is 0-1: whether the image would wrongly retrieve for hard negatives.
- Mark has_unsupported_capability true if the card claims abilities missing from the schema.
- Be strict about readable text: if important labels are malformed, set ocr_text_correct false.
""".strip()


def _normalize_response(raw: Dict[str, Any], required: List[str], labels: List[str]) -> Dict[str, Any]:
    required_by_key = {_norm_key(x): x for x in required}
    labels_by_key = {_norm_key(x): x for x in labels}

    matched_raw = _clean_list(raw.get("matched_required_concepts"), max_items=40)
    missing_raw = _clean_list(raw.get("missing_required_concepts"), max_items=40)
    found_raw = _clean_list(raw.get("ocr_found_labels"), max_items=30)
    missing_labels_raw = _clean_list(raw.get("ocr_missing_labels"), max_items=30)

    matched = []
    for item in matched_raw:
        key = _norm_key(item)
        if key in required_by_key:
            matched.append(required_by_key[key])
        else:
            for req_key, req in required_by_key.items():
                if key and (key in req_key or req_key in key):
                    matched.append(req)
                    break
    matched = _clean_list(matched, max_items=40)

    matched_keys = {_norm_key(x) for x in matched}
    missing = []
    for item in missing_raw:
        key = _norm_key(item)
        if key in required_by_key:
            missing.append(required_by_key[key])
    for req in required:
        if _norm_key(req) not in matched_keys:
            missing.append(req)
    missing = _clean_list(missing, max_items=40)

    found_labels = []
    for item in found_raw:
        key = _norm_key(item)
        if key in labels_by_key:
            found_labels.append(labels_by_key[key])
        else:
            for lab_key, lab in labels_by_key.items():
                if key and (key in lab_key or lab_key in key):
                    found_labels.append(lab)
                    break
    found_labels = _clean_list(found_labels, max_items=30)

    found_label_keys = {_norm_key(x) for x in found_labels}
    missing_labels = []
    for item in missing_labels_raw:
        key = _norm_key(item)
        if key in labels_by_key:
            missing_labels.append(labels_by_key[key])
    for lab in labels:
        if _norm_key(lab) not in found_label_keys:
            missing_labels.append(lab)
    missing_labels = _clean_list(missing_labels, max_items=30)

    out = dict(raw)
    out["matched_required_concepts"] = matched
    out["missing_required_concepts"] = missing
    out["ocr_found_labels"] = found_labels
    out["ocr_missing_labels"] = missing_labels
    out["detected_concepts"] = _clean_list(raw.get("detected_concepts"), max_items=40)
    out["unsupported_concepts"] = _clean_list(raw.get("unsupported_concepts"), max_items=30)
    out["observed_skill"] = _clean_text(raw.get("observed_skill"), max_len=160)
    out["visual_summary"] = _clean_text(raw.get("visual_summary"), max_len=300)
    out["notes"] = _clean_text(raw.get("notes"), max_len=300)
    out["positive_query_score"] = _bounded_float(raw.get("positive_query_score"))
    out["hard_negative_score"] = _bounded_float(raw.get("hard_negative_score"))
    out["ocr_text_correct"] = bool(raw.get("ocr_text_correct")) and not missing_labels
    out["should_match_positive_queries"] = bool(raw.get("should_match_positive_queries"))
    out["has_unsupported_capability"] = bool(raw.get("has_unsupported_capability")) or bool(out["unsupported_concepts"])
    return out


def score_verification(
    normalized: Dict[str, Any],
    required: List[str],
    labels: List[str],
    min_coverage: float,
    max_hallucination: float,
    min_readability: float,
    min_specificity: float,
) -> Tuple[Dict[str, float], str, List[str]]:
    required_count = max(1, len(required))
    matched_count = len(_clean_list(normalized.get("matched_required_concepts"), max_items=100))
    detected_count = max(1, len(_clean_list(normalized.get("detected_concepts"), max_items=100)))
    unsupported_count = len(_clean_list(normalized.get("unsupported_concepts"), max_items=100))

    coverage = matched_count / required_count
    hallucination = unsupported_count / detected_count
    if normalized.get("has_unsupported_capability"):
        hallucination = max(hallucination, 0.34)

    if labels:
        readability = len(_clean_list(normalized.get("ocr_found_labels"), max_items=100)) / max(1, len(labels))
        if normalized.get("ocr_text_correct"):
            readability = max(readability, 0.9)
    else:
        readability = 1.0 if normalized.get("ocr_text_correct", True) else 0.75

    positive = _bounded_float(normalized.get("positive_query_score"))
    negative = _bounded_float(normalized.get("hard_negative_score"))
    specificity = positive - negative
    overall = 0.45 * coverage + 0.25 * readability + 0.25 * max(0.0, specificity) + 0.05 * (1.0 - hallucination)

    scores = {
        "coverage": round(coverage, 4),
        "hallucination": round(hallucination, 4),
        "readability": round(readability, 4),
        "positive_query_score": round(positive, 4),
        "hard_negative_score": round(negative, 4),
        "specificity": round(specificity, 4),
        "overall": round(max(0.0, min(1.0, overall)), 4),
    }

    reasons: List[str] = []
    if coverage < min_coverage:
        reasons.append(f"coverage {coverage:.3f} < {min_coverage:.3f}")
    if hallucination > max_hallucination:
        reasons.append(f"hallucination {hallucination:.3f} > {max_hallucination:.3f}")
    if readability < min_readability:
        reasons.append(f"readability {readability:.3f} < {min_readability:.3f}")
    if specificity < min_specificity:
        reasons.append(f"specificity {specificity:.3f} < {min_specificity:.3f}")
    if not normalized.get("should_match_positive_queries"):
        reasons.append("MLLM says image should not match positive queries")
    if normalized.get("has_unsupported_capability"):
        reasons.append("MLLM detected unsupported capability")

    return scores, ("keep" if not reasons else "reject"), reasons


def _card_id_from_path(path: str | Path) -> str:
    name = Path(path).name
    m = re.match(r"(candidate_\d+_[A-Za-z0-9_]+)_skill_card\.png", name)
    if m:
        return m.group(1)
    return Path(path).stem


def _load_plan(path: Path) -> Optional[VisualPlan]:
    if not path.exists():
        return None
    try:
        return VisualPlan.model_validate(load_json(path))
    except Exception:
        return None


def verify_skill_dir(
    verifier: LocalVisionVerifier,
    source_skill_dir: str | Path,
    output_skill_dir: str | Path,
    min_coverage: float = 0.45,
    max_hallucination: float = 0.25,
    min_readability: float = 0.45,
    min_specificity: float = 0.15,
    min_overall: float = 0.45,
    top_k: int = 3,
    keep_best_if_none: bool = True,
    max_images: Optional[int] = None,
    resume: bool = False,
) -> SkillVerificationReport:
    source_skill_dir = Path(source_skill_dir)
    output_skill_dir = Path(output_skill_dir)
    output_skill_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_skill_dir / "verification_report.json"
    verified_bundle_path = output_skill_dir / "verified_summary_bundle.json"
    if resume and report_path.exists() and verified_bundle_path.exists():
        return SkillVerificationReport.model_validate(load_json(report_path))

    bundle_path = source_skill_dir / "summary_bundle.json"
    if not bundle_path.exists():
        raise FileNotFoundError(f"missing summary_bundle.json: {source_skill_dir}")
    bundle = SummaryBundle.model_validate(load_json(bundle_path))
    schema_path = Path(bundle.structured_schema_path)
    if not schema_path.exists():
        schema_path = source_skill_dir / "skill_schema.json"
    schema = SkillSchema.model_validate(load_json(schema_path))
    plan_path = Path(bundle.visual_plan_path)
    if not plan_path.exists():
        plan_path = source_skill_dir / "visual_plan.json"
    plan = _load_plan(plan_path)

    images = list(bundle.images)
    if max_images is not None:
        images = images[: max(0, max_images)]

    results: List[ImageVerification] = []
    thresholds = {
        "min_coverage": min_coverage,
        "max_hallucination": max_hallucination,
        "min_readability": min_readability,
        "min_specificity": min_specificity,
        "min_overall": min_overall,
    }

    results_by_index: List[Optional[ImageVerification]] = [None] * len(images)
    pending: List[Dict[str, Any]] = []
    for idx, image in enumerate(images):
        image_path = Path(image.image_path)
        ok, image_state = _image_ok(image_path)
        card_id = _card_id_from_path(image_path)
        if not ok:
            scores = {"coverage": 0.0, "hallucination": 1.0, "readability": 0.0, "specificity": -1.0, "overall": 0.0}
            results_by_index[idx] = ImageVerification(
                image_path=str(image_path),
                card_id=card_id,
                card_type=image.type,
                caption=image.caption,
                scores=scores,
                decision="reject",
                reject_reasons=[image_state],
            )
            continue

        required = required_concepts_for_card(schema, plan, image)
        labels = expected_labels_for_card(plan, image)
        hard_negatives = hard_negative_concepts(schema, plan, image)
        pending.append(
            {
                "idx": idx,
                "image": image,
                "image_path": image_path,
                "card_id": card_id,
                "required": required,
                "labels": labels,
                "prompt": build_verification_prompt(schema, required, labels, hard_negatives, image),
            }
        )

    raw_texts: Dict[int, str] = {}
    batch_size = max(1, int(getattr(verifier, "batch_size", 1)))
    pos = 0
    while pos < len(pending):
        current_batch_size = min(batch_size, len(pending) - pos)
        batch = pending[pos : pos + current_batch_size]
        jobs = [(item["image_path"], item["prompt"]) for item in batch]
        try:
            outputs = verifier.verify_images(jobs)
        except RuntimeError as exc:
            if current_batch_size > 1 and _is_cuda_oom(exc):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                batch_size = max(1, current_batch_size // 2)
                continue
            raise
        for item, raw_text in zip(batch, outputs):
            raw_texts[item["idx"]] = raw_text
        pos += current_batch_size

    for item in pending:
        idx = item["idx"]
        image = item["image"]
        image_path = item["image_path"]
        card_id = item["card_id"]
        required = item["required"]
        labels = item["labels"]
        raw_text = raw_texts[idx]
        try:
            raw = extract_json_object(raw_text)
        except Exception as exc:
            raw = {
                "observed_skill": "",
                "visual_summary": "",
                "detected_concepts": [],
                "matched_required_concepts": [],
                "missing_required_concepts": required,
                "unsupported_concepts": [],
                "ocr_text_correct": False,
                "ocr_found_labels": [],
                "ocr_missing_labels": labels,
                "positive_query_score": 0.0,
                "hard_negative_score": 1.0,
                "should_match_positive_queries": False,
                "has_unsupported_capability": False,
                "notes": f"JSON parse failed: {exc!r}; raw={raw_text[:500]!r}",
            }
        normalized = _normalize_response(raw, required, labels)
        scores, decision, reasons = score_verification(
            normalized,
            required,
            labels,
            min_coverage=min_coverage,
            max_hallucination=max_hallucination,
            min_readability=min_readability,
            min_specificity=min_specificity,
        )
        if scores["overall"] < min_overall:
            decision = "reject"
            reasons.append(f"overall {scores['overall']:.3f} < {min_overall:.3f}")

        results_by_index[idx] = ImageVerification(
            image_path=str(image_path),
            card_id=card_id,
            card_type=image.type,
            caption=image.caption,
            observed_skill=normalized.get("observed_skill", ""),
            visual_summary=normalized.get("visual_summary", ""),
            detected_concepts=normalized.get("detected_concepts", []),
            matched_required_concepts=normalized.get("matched_required_concepts", []),
            missing_required_concepts=normalized.get("missing_required_concepts", []),
            unsupported_concepts=normalized.get("unsupported_concepts", []),
            ocr_text_correct=bool(normalized.get("ocr_text_correct")),
            ocr_found_labels=normalized.get("ocr_found_labels", []),
            ocr_missing_labels=normalized.get("ocr_missing_labels", []),
            positive_query_score=_bounded_float(normalized.get("positive_query_score")),
            hard_negative_score=_bounded_float(normalized.get("hard_negative_score")),
            should_match_positive_queries=bool(normalized.get("should_match_positive_queries")),
            has_unsupported_capability=bool(normalized.get("has_unsupported_capability")),
            notes=normalized.get("notes", ""),
            raw_response=raw,
            scores=scores,
            decision=decision,
            reject_reasons=_clean_list(reasons, max_items=12),
        )

    results = [result for result in results_by_index if result is not None]

    sorted_kept = sorted(
        [r for r in results if r.decision == "keep"],
        key=lambda r: r.scores.get("overall", 0.0),
        reverse=True,
    )
    selected = sorted_kept[: max(1, top_k)] if top_k > 0 else sorted_kept
    if not selected and keep_best_if_none and results:
        best = max(results, key=lambda r: r.scores.get("overall", 0.0))
        best.decision = "forced_keep"
        best.reject_reasons = _clean_list(best.reject_reasons + ["forced best image because no card passed thresholds"], max_items=12)
        selected = [best]

    selected_paths = {r.image_path for r in selected}
    source_images_by_path = {str(Path(img.image_path)): img for img in bundle.images}
    selected_summary_images: List[SummaryImage] = []
    for result in selected:
        src = source_images_by_path.get(str(Path(result.image_path)))
        if src is not None:
            selected_summary_images.append(src)

    verified_bundle = SummaryBundle(
        skill_id=bundle.skill_id,
        skill_name=bundle.skill_name,
        text_summary=bundle.text_summary,
        structured_schema_path=bundle.structured_schema_path,
        visual_plan_path=bundle.visual_plan_path,
        images=selected_summary_images,
        metadata={
            **bundle.metadata,
            "verification_source_bundle": str(bundle_path),
            "verification_report": str(report_path),
            "verification_model": verifier.cfg.model_path,
            "verification_thresholds": thresholds,
            "num_candidate_images": len(results),
            "num_selected_images": len(selected_summary_images),
        },
    )
    save_json(verified_bundle, verified_bundle_path)

    report = SkillVerificationReport(
        skill_id=bundle.skill_id,
        skill_name=bundle.skill_name,
        source_dir=str(source_skill_dir),
        source_bundle_path=str(bundle_path),
        verified_bundle_path=str(verified_bundle_path),
        images=results,
        selected_images=[r.image_path for r in selected],
        rejected_images=[r.image_path for r in results if r.image_path not in selected_paths],
        thresholds=thresholds,
        metadata={
            "created_at_unix": time.time(),
            "model_path": verifier.cfg.model_path,
            "top_k": top_k,
            "keep_best_if_none": keep_best_if_none,
        },
    )
    save_json(report, report_path)
    return report
