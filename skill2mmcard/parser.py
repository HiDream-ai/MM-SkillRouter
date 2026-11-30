from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List

from .io_utils import extract_json_object
from .local_qwen3 import LocalQwen3
from .prompts import JSON_ONLY_RULES, SKILL_SCHEMA_PROMPT, VISUAL_PLAN_PROMPT
from .schema import SkillSchema, VisualPlan


SYSTEM = (
    "You output strict JSON only. Do not reveal reasoning. "
    "Do not use markdown. Do not use ellipsis or placeholders."
)

CANDIDATE_CARD_IDS = [
    "candidate_1_core_summary",
    "candidate_2_query_match",
    "candidate_3_io_contract",
    "candidate_4_execution_path",
    "candidate_5_negative_filter",
]


def _fill_prompt_template(template: str, **kwargs: str) -> str:
    out = template
    for key, value in kwargs.items():
        out = out.replace("{" + key + "}", value)
    return out


def _safe_id(text: str, fallback: str = "skill") -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", text, flags=re.UNICODE).strip("._-")
    if not text:
        text = fallback
    if len(text) > 80:
        text = text[:70].rstrip("._-") + "_" + hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
    return text


def _first_title(text: str) -> str:
    m = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
    if m:
        return m.group(1).strip()[:80]
    m = re.search(r'"name"\s*:\s*"([^"]+)"', text)
    if m:
        return m.group(1).strip()[:80]
    m = re.search(r'"skill_name"\s*:\s*"([^"]+)"', text)
    if m:
        return m.group(1).strip()[:80]
    return "Generic Skill"


def _first_sentence(text: str, max_chars: int = 160) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return ""
    parts = re.split(r"[。！？.!?；;]\s*", text)
    sent = next((p.strip() for p in parts if len(p.strip()) >= 8), text)
    if len(sent) > max_chars:
        sent = sent[: max_chars - 1].rstrip() + "…"
    return sent


def _as_str(value: Any) -> str:
    if value is None or value is Ellipsis:
        return ""
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def _clean_list(value: Any, max_items: int = 12) -> List[str]:
    if value is None or value is Ellipsis:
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
        s = _as_str(item)
        if not s or s in {"...", "[...]", "…", "null", "None"}:
            continue
        if s.lower() in {"unknown", "n/a", "none"}:
            continue
        if len(s) > 120:
            s = s[:119].rstrip() + "…"
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= max_items:
            break
    return out


def _extract_param_like(text: str) -> List[str]:
    items = []
    items += re.findall(r"`([A-Za-z_][A-Za-z0-9_]{2,})`", text)
    items += re.findall(r"\b([a-z][a-z0-9_]{2,})\s*[:=]", text)
    for key in ["api_key", "query", "prompt", "text", "image", "file", "url", "path", "model_id", "parameters"]:
        if key in text.lower():
            items.append(key)
    return _clean_list(items, max_items=8)


def _extract_outputs(text: str) -> List[str]:
    low = text.lower()
    candidates = []
    for word in [
        "response", "result", "json", "image", "file", "text", "answer", "summary", "code",
        "status_code", "model_output", "inference_response", "report", "chart", "data",
        "响应", "结果", "图片", "文件", "答案", "摘要", "代码", "报告", "图表", "数据",
    ]:
        if word.lower() in low:
            candidates.append(word)
    return _clean_list(candidates, max_items=8)


def _normalize_skill_data(data: Dict[str, Any], skill_text: str) -> Dict[str, Any]:
    title = _first_title(skill_text)
    desc = _first_sentence(skill_text, 180)
    skill_id = _safe_id(data.get("skill_id") or title)

    return {
        "skill_id": skill_id,
        "skill_name": _as_str(data.get("skill_name")) or title,
        "short_name": _as_str(data.get("short_name")) or title[:40],
        "domain": _clean_list(data.get("domain"), 8) or ["General"],
        "task_type": _clean_list(data.get("task_type"), 8) or ["Skill Execution"],
        "main_intents": _clean_list(data.get("main_intents"), 8) or [desc or title],
        "trigger_queries": _clean_list(data.get("trigger_queries"), 12) or [title],
        "inputs": _clean_list(data.get("inputs"), 12) or _extract_param_like(skill_text) or ["user_query"],
        "outputs": _clean_list(data.get("outputs"), 12) or _extract_outputs(skill_text) or ["result"],
        "tools_or_classes": _clean_list(data.get("tools_or_classes"), 12),
        "api_endpoints": _clean_list(data.get("api_endpoints"), 12),
        "preconditions": _clean_list(data.get("preconditions"), 8),
        "constraints": _clean_list(data.get("constraints"), 8),
        "error_modes": _clean_list(data.get("error_modes"), 8),
        "negative_intents": _clean_list(data.get("negative_intents"), 8),
        "visual_core": _as_str(data.get("visual_core")) or desc or f"{title} processes user input and returns structured results.",
        "source_evidence": _clean_list(data.get("source_evidence"), 8) or ([desc] if desc else []),
    }


def _fallback_skill_schema(skill_text: str) -> SkillSchema:
    return SkillSchema.model_validate(_normalize_skill_data({}, skill_text))


def _short_labels(items: List[str], max_items: int) -> List[str]:
    out = []
    for x in items:
        x = _as_str(x)
        if not x:
            continue
        x = x.replace("_", " ")
        if len(x) > 32:
            x = x[:31].rstrip() + "…"
        out.append(x)
        if len(out) >= max_items:
            break
    return out


def _candidate_defaults(card_id: str, schema: SkillSchema) -> Dict[str, Any]:
    common_targets = _clean_list(schema.trigger_queries + schema.main_intents, 6)
    key_labels = _short_labels(schema.inputs[:2] + schema.api_endpoints[:2] + schema.outputs[:3], 7)
    if not key_labels:
        key_labels = _short_labels(schema.domain + schema.task_type + schema.outputs, 7)

    cfg = {
        "candidate_1_core_summary": {
            "title": schema.skill_name,
            "subtitle": "Core skill summary",
            "purpose": "general retrieval summary",
            "layout": "center capability with sparse query and output cues",
            "prompt": f"Minimal hub-and-spoke technical background for {schema.short_name}, abstract icons, clean white space, no readable text.",
            "targets": common_targets,
            "must": schema.main_intents[:3] + schema.outputs[:2],
        },
        "candidate_2_query_match": {
            "title": schema.skill_name,
            "subtitle": "Query match cues",
            "purpose": "show user intents that should retrieve this skill",
            "layout": "query cards pointing to one capability block",
            "prompt": f"Clean query-to-result bridge background for {schema.short_name}, simple arrows and abstract search icons, no readable text.",
            "targets": common_targets,
            "must": schema.trigger_queries[:4] + schema.main_intents[:2],
        },
        "candidate_3_io_contract": {
            "title": schema.skill_name,
            "subtitle": "Inputs to outputs",
            "purpose": "show input and output contract",
            "layout": "left inputs, center skill, right outputs",
            "prompt": f"Minimal input-output pipeline background for {schema.short_name}, soft geometric panels, no readable text.",
            "targets": _clean_list(schema.inputs + schema.outputs, 6),
            "must": schema.inputs[:3] + schema.outputs[:3],
        },
        "candidate_4_execution_path": {
            "title": schema.skill_name,
            "subtitle": "Shortest execution path",
            "purpose": "show the shortest action path",
            "layout": "compact step path from user intent to result",
            "prompt": f"Clean step-by-step route background for {schema.short_name}, five abstract nodes connected by arrows, no readable text.",
            "targets": _clean_list(schema.api_endpoints + schema.tools_or_classes + schema.main_intents, 6),
            "must": schema.tools_or_classes[:2] + schema.api_endpoints[:3] + schema.outputs[:1],
        },
        "candidate_5_negative_filter": {
            "title": schema.skill_name,
            "subtitle": "Boundary cues",
            "purpose": "separate this skill from nearby hard negatives",
            "layout": "target concept with boundary cues and excluded nearby tasks",
            "prompt": f"Minimal target-with-boundaries background for {schema.short_name}, central target and faint excluded side paths, no readable text.",
            "targets": common_targets,
            "must": schema.main_intents[:3] + schema.negative_intents[:3],
        },
    }[card_id]

    return {
        "card_id": card_id,
        "card_type": "overview",
        "title": cfg["title"],
        "subtitle": cfg["subtitle"],
        "purpose": cfg["purpose"],
        "retrieval_targets": _clean_list(cfg["targets"], 6),
        "layout": cfg["layout"],
        "must_show": _clean_list(cfg["must"], 6),
        "avoid_showing": _clean_list(schema.negative_intents, 6),
        "qwen_image_prompt": cfg["prompt"],
        "exact_text_overlays": key_labels,
        "elements": [],
    }


def _normalize_card(card: Dict[str, Any], card_id: str, schema: SkillSchema) -> Dict[str, Any]:
    default = _candidate_defaults(card_id, schema)
    return {
        "card_id": card_id,
        "card_type": "overview",
        "title": _as_str(card.get("title")) or default["title"],
        "subtitle": _as_str(card.get("subtitle")) or default["subtitle"],
        "purpose": _as_str(card.get("purpose")) or default["purpose"],
        "retrieval_targets": _clean_list(card.get("retrieval_targets"), 6) or default["retrieval_targets"],
        "layout": _as_str(card.get("layout")) or default["layout"],
        "must_show": _clean_list(card.get("must_show"), 6) or default["must_show"],
        "avoid_showing": _clean_list(card.get("avoid_showing"), 6) or default["avoid_showing"],
        "qwen_image_prompt": _as_str(card.get("qwen_image_prompt")) or default["qwen_image_prompt"],
        "exact_text_overlays": _clean_list(card.get("exact_text_overlays"), 8) or default["exact_text_overlays"],
        "elements": card.get("elements") if isinstance(card.get("elements"), list) else [],
    }


def _normalize_visual_data(data: Dict[str, Any], schema: SkillSchema) -> Dict[str, Any]:
    raw_cards = data.get("cards")
    if not isinstance(raw_cards, list):
        raw_cards = []

    by_id: Dict[str, Dict[str, Any]] = {}
    for c in raw_cards:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("card_id") or "").strip()
        if cid in CANDIDATE_CARD_IDS:
            by_id[cid] = c

    cards = [_normalize_card(by_id.get(cid, {}), cid, schema) for cid in CANDIDATE_CARD_IDS]
    return {
        "skill_id": schema.skill_id,
        "visual_summary_goal": _as_str(data.get("visual_summary_goal")) or f"Generate five concise candidate summary images for {schema.skill_name}.",
        "style": _as_str(data.get("style")) or "minimal technical summary card, high contrast, sparse text, white background",
        "cards": cards,
    }


def _fallback_visual_plan(schema: SkillSchema) -> VisualPlan:
    return VisualPlan.model_validate(_normalize_visual_data({}, schema))


def _repair_prompt(raw: str, error: str, target: str) -> str:
    return f"""
Repair the following failed {target} output into one valid JSON object.

{JSON_ONLY_RULES}

Validation or parse error:
{error}

Failed output:
{raw[:5000]}
"""


class SkillParser:
    def __init__(self, llm: LocalQwen3, max_retries: int = 1, use_fallback: bool = True):
        self.llm = llm
        self.max_retries = max_retries
        self.use_fallback = use_fallback

    def _make_prompt(self, skill_files: str) -> str:
        return _fill_prompt_template(SKILL_SCHEMA_PROMPT, json_only_rules=JSON_ONLY_RULES, skill_files=skill_files)

    def parse(self, skill_files: str) -> SkillSchema:
        return self.parse_batch([skill_files])[0]

    def parse_batch(self, skill_files_list):
        if not skill_files_list:
            return []
        prompts = [self._make_prompt(x) for x in skill_files_list]
        conversations = [(SYSTEM, prompt) for prompt in prompts]
        raws = self.llm.batch_chat(conversations) if hasattr(self.llm, "batch_chat") else [self.llm.chat(SYSTEM, p) for p in prompts]
        results = [None] * len(skill_files_list)
        repair_jobs = []
        for i, (raw, skill_text) in enumerate(zip(raws, skill_files_list)):
            try:
                data = extract_json_object(raw)
                data = _normalize_skill_data(data, skill_text)
                results[i] = SkillSchema.model_validate(data)
            except Exception as exc:
                repair_jobs.append((i, raw, repr(exc), skill_text))
        if repair_jobs and self.max_retries > 0:
            repair_prompts = [_repair_prompt(raw, error, "SkillSchema") for _, raw, error, _ in repair_jobs]
            try:
                repair_raws = self.llm.batch_chat([(SYSTEM, p) for p in repair_prompts]) if hasattr(self.llm, "batch_chat") else [self.llm.chat(SYSTEM, p) for p in repair_prompts]
            except Exception:
                repair_raws = [""] * len(repair_jobs)
            for job, raw in zip(repair_jobs, repair_raws):
                i, _, _, skill_text = job
                try:
                    data = extract_json_object(raw)
                    data = _normalize_skill_data(data, skill_text)
                    results[i] = SkillSchema.model_validate(data)
                except Exception:
                    if self.use_fallback:
                        results[i] = _fallback_skill_schema(skill_text)
                    else:
                        raise
        for i, item in enumerate(results):
            if item is None:
                if self.use_fallback:
                    results[i] = _fallback_skill_schema(skill_files_list[i])
                else:
                    raise ValueError("Failed to parse SkillSchema and fallback is disabled.")
        return results


class VisualPlanner:
    def __init__(self, llm: LocalQwen3, max_retries: int = 1, use_fallback: bool = True):
        self.llm = llm
        self.max_retries = max_retries
        self.use_fallback = use_fallback

    def _make_prompt(self, schema: SkillSchema) -> str:
        schema_json = json.dumps(schema.model_dump(), ensure_ascii=False, indent=2)
        return _fill_prompt_template(VISUAL_PLAN_PROMPT, json_only_rules=JSON_ONLY_RULES, skill_schema_json=schema_json)

    def plan(self, schema: SkillSchema) -> VisualPlan:
        return self.plan_batch([schema])[0]

    def plan_batch(self, schemas):
        if not schemas:
            return []
        prompts = [self._make_prompt(schema) for schema in schemas]
        conversations = [(SYSTEM, prompt) for prompt in prompts]
        raws = self.llm.batch_chat(conversations) if hasattr(self.llm, "batch_chat") else [self.llm.chat(SYSTEM, p) for p in prompts]
        results = [None] * len(schemas)
        repair_jobs = []
        for i, (raw, schema) in enumerate(zip(raws, schemas)):
            try:
                data = extract_json_object(raw)
                data = _normalize_visual_data(data, schema)
                results[i] = VisualPlan.model_validate(data)
            except Exception as exc:
                repair_jobs.append((i, raw, repr(exc), schema))
        if repair_jobs and self.max_retries > 0:
            repair_prompts = [_repair_prompt(raw, error, "VisualPlan") for _, raw, error, _ in repair_jobs]
            try:
                repair_raws = self.llm.batch_chat([(SYSTEM, p) for p in repair_prompts]) if hasattr(self.llm, "batch_chat") else [self.llm.chat(SYSTEM, p) for p in repair_prompts]
            except Exception:
                repair_raws = [""] * len(repair_jobs)
            for job, raw in zip(repair_jobs, repair_raws):
                i, _, _, schema = job
                try:
                    data = extract_json_object(raw)
                    data = _normalize_visual_data(data, schema)
                    results[i] = VisualPlan.model_validate(data)
                except Exception:
                    if self.use_fallback:
                        results[i] = _fallback_visual_plan(schema)
                    else:
                        raise
        for i, item in enumerate(results):
            if item is None:
                if self.use_fallback:
                    results[i] = _fallback_visual_plan(schemas[i])
                else:
                    raise ValueError("Failed to parse VisualPlan and fallback is disabled.")
        return results
