from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any

def card_text(card: dict[str, Any], max_schema_chars: int) -> str:
    retrieval_text = str(card.get("retrieval_text") or "").strip()
    full_skill = str(card.get("full_skill") or "").strip()
    skill_format = str(card.get("skill_format") or "").strip()
    if retrieval_text:
        content = retrieval_text
        label = "skill"
    elif full_skill or skill_format == "full_skill":
        content = full_skill or str(card.get("text") or "").strip()
        label = "full_skill"
    else:
        content = str(card.get("skill_summary") or card.get("skill_summery") or card.get("schema") or card.get("text") or "").strip()
        label = "skill_summary"
    if max_schema_chars > 0 and len(content) > max_schema_chars:
        content = content[:max_schema_chars] + "...<truncated>"
    pieces = [f"{label}: {content}" if content else "skill_summary: NULL"]
    keywords = card.get("keywords") or []
    if isinstance(keywords, list) and keywords:
        pieces.append("keywords: " + ", ".join(str(x) for x in keywords[:80] if str(x).strip()))
    caption = str(card.get("image_caption") or "").strip()
    if caption:
        pieces.append(f"skill_summary_image: {caption}")
    return "\n".join(pieces).strip()


def valid_image(path: Any) -> str:
    value = str(path or "").strip()
    if not value:
        return ""
    if value.startswith("file://"):
        raw = value[len("file://"):]
    else:
        raw = value
    return raw if Path(raw).exists() else ""


def build_pair(row: dict[str, Any], card: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    query = str(row.get("query") or "")[: args.max_query_chars]
    keywords = row.get("keywords") or []
    if isinstance(keywords, list) and keywords:
        query += "\nquery_keywords: " + ", ".join(str(x) for x in keywords[:80] if str(x).strip())
    doc = card_text(card, args.max_schema_chars)
    text = (
        f"<Instruct>: {args.rerank_instruction}\n\n"
        f"<Query>:\n{query}\n\n"
        f"<Document>:\n{doc}\n\n"
        "Does the Document satisfy the Query? Answer yes or no."
    )
    query_image = valid_image(row.get("query_image") or (row.get("query_multimodal") or {}).get("image"))
    doc_image = valid_image(card.get("image_overview"))
    return {"text": text, "query_image": query_image, "doc_image": doc_image}


def build_messages(pair: dict[str, Any], args: argparse.Namespace):
    content = []
    if pair.get("query_image"):
        content.append({"type": "image", "image": "file://" + pair["query_image"]})
    if pair.get("doc_image"):
        content.append({"type": "image", "image": "file://" + pair["doc_image"]})
    content.append({"type": "text", "text": pair["text"]})
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. The answer can only be "yes" or "no".',
                }
            ],
        },
        {"role": "user", "content": content},
    ]
