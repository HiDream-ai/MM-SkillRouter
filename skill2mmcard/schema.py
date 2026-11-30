from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SkillSchema(BaseModel):
    skill_id: str = Field(..., description="Stable identifier for the skill")
    skill_name: str
    short_name: str
    domain: List[str] = Field(default_factory=list)
    task_type: List[str] = Field(default_factory=list)
    main_intents: List[str] = Field(default_factory=list)
    trigger_queries: List[str] = Field(default_factory=list)
    inputs: List[str] = Field(default_factory=list)
    outputs: List[str] = Field(default_factory=list)
    tools_or_classes: List[str] = Field(default_factory=list)
    api_endpoints: List[str] = Field(default_factory=list)
    preconditions: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)
    error_modes: List[str] = Field(default_factory=list)
    negative_intents: List[str] = Field(default_factory=list)
    visual_core: str
    source_evidence: List[str] = Field(default_factory=list)


class CardElement(BaseModel):
    type: str
    text: Optional[str] = None
    label: Optional[str] = None
    items: List[str] = Field(default_factory=list)
    icon: Optional[str] = None
    position: Optional[str] = None


class VisualCardPlan(BaseModel):
    card_id: str
    card_type: str
    title: str
    subtitle: str
    purpose: str
    retrieval_targets: List[str] = Field(default_factory=list)
    layout: str
    must_show: List[str] = Field(default_factory=list)
    avoid_showing: List[str] = Field(default_factory=list)
    qwen_image_prompt: str
    exact_text_overlays: List[str] = Field(default_factory=list)
    elements: List[CardElement] = Field(default_factory=list)


class VisualPlan(BaseModel):
    skill_id: str
    visual_summary_goal: str
    style: str = "clean technical diagram, high contrast, white background"
    cards: List[VisualCardPlan]


class SummaryImage(BaseModel):
    type: str
    image_path: str
    caption: str
    retrieval_targets: List[str] = Field(default_factory=list)


class SummaryBundle(BaseModel):
    skill_id: str
    skill_name: str
    text_summary: str
    structured_schema_path: str
    visual_plan_path: str
    images: List[SummaryImage]
    metadata: Dict[str, Any] = Field(default_factory=dict)
