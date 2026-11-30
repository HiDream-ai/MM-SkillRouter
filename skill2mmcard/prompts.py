from __future__ import annotations

JSON_ONLY_RULES = """
CRITICAL OUTPUT RULES:
- Return exactly ONE valid JSON object.
- The first non-space character must be { and the last non-space character must be }.
- Do not output reasoning, analysis, explanation, markdown, code fences, comments, or "Here is ...".
- Do not use placeholders: no ..., no [...], no ["..."], no null placeholder values.
- Every list item must be a concrete string. If unknown, use [].
- Keep strings concise and factual.
"""

SKILL_SCHEMA_PROMPT = """
You are building a multimodal skill router. Convert the given skill documents and code into a retrieval-oriented skill schema.

{json_only_rules}

The JSON object must follow this structure:
{
  "skill_id": "lowercase_snake_case_id",
  "skill_name": "human readable skill name",
  "short_name": "short skill name",
  "domain": ["concrete domain string"],
  "task_type": ["concrete task type string"],
  "main_intents": ["concrete user intent string"],
  "trigger_queries": ["natural language query that should retrieve this skill"],
  "inputs": ["input field or argument"],
  "outputs": ["output or return value"],
  "tools_or_classes": ["class, function, module, or tool name"],
  "api_endpoints": ["API endpoint or local function"],
  "preconditions": ["requirement before using the skill"],
  "constraints": ["limit, risk, or assumption"],
  "error_modes": ["common error or failure case"],
  "negative_intents": ["nearby query that should NOT retrieve this skill"],
  "visual_core": "one sentence describing the central visual diagram for the skill",
  "source_evidence": ["short evidence snippet from the input files"]
}

Rules:
1. Optimize for retrieval, not for prose quality.
2. Keep trigger_queries diverse: Chinese, English, API-style, user-task-style.
3. Include hard negative intents from the same broad domain.
4. Do not invent capabilities not supported by the files.
5. Preserve function names, parameter names, endpoint names, and error names when present.
6. If a field is unknown, use [] for lists or an empty string for strings. Do not use ellipsis.

Skill files:
{skill_files}
"""

VISUAL_PLAN_PROMPT = """
You are designing concise candidate image summaries for a multimodal skill router.

Given a skill schema, create exactly FIVE candidate overview cards. These are alternative summary images for the same skill. They will be selected later by retrieval-aware scoring with Qwen3-VL-Embedding.

{json_only_rules}

The JSON object must follow this structure:
{
  "skill_id": "same as schema skill_id",
  "visual_summary_goal": "brief goal",
  "style": "minimal technical summary card, high contrast, sparse text, white background",
  "cards": [
    {
      "card_id": "candidate_1_core_summary",
      "card_type": "overview",
      "title": "short skill title",
      "subtitle": "3-8 word subtitle",
      "purpose": "core retrieval summary",
      "retrieval_targets": ["short positive query concept"],
      "layout": "short layout description",
      "must_show": ["3-6 critical concepts"],
      "avoid_showing": ["unsupported or confusing concept"],
      "qwen_image_prompt": "background-only prompt, no text",
      "exact_text_overlays": ["short exact label rendered by code"],
      "elements": []
    }
  ]
}

You must create these five cards:
1. candidate_1_core_summary: the most general skill summary.
2. candidate_2_query_match: emphasize user queries that should retrieve this skill.
3. candidate_3_io_contract: emphasize inputs and outputs.
4. candidate_4_execution_path: emphasize the shortest execution path.
5. candidate_5_negative_filter: emphasize what makes this skill different from nearby hard negatives.

Rules for concise image instructions:
1. The qwen_image_prompt must be under 55 words.
2. qwen_image_prompt must ask for background, icons, and abstract structure only.
3. qwen_image_prompt must say: "no readable text".
4. Do not put function names, endpoints, parameters, or exact labels inside qwen_image_prompt.
5. Put all exact text in exact_text_overlays.
6. exact_text_overlays must contain 4-8 short labels only.
7. retrieval_targets must contain 3-6 short phrases.
8. must_show must contain only the key concepts needed for retrieval.
9. avoid_showing should include confusing nearby tasks or unsupported capabilities.
10. Do not put dense constraints in overview candidates.
11. All five cards must be about the same skill, but use different visual metaphors.
12. If unknown, use [] for lists. Do not use ellipsis.

Recommended visual metaphors:
- hub-and-spoke
- input-to-output pipeline
- query-to-result bridge
- checklist dashboard
- target-with-boundaries

Skill schema:
{skill_schema_json}
"""
