from __future__ import annotations

import argparse
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
import torch
import torch.nn.functional as F
from qwen_vl_utils.vision_process import process_vision_info
from transformers.modeling_outputs import ModelOutput
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLConfig, Qwen3VLModel, Qwen3VLPreTrainedModel
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor



def last_token_pool(hidden, mask):
    positions = torch.arange(mask.size(1), device=mask.device).expand_as(mask)
    last = positions.masked_fill(mask == 0, -1).amax(dim=1)
    return hidden[torch.arange(len(hidden), device=hidden.device), last]


@dataclass
class Qwen3VLForEmbeddingOutput(ModelOutput):
    last_hidden_state: Optional[torch.FloatTensor] = None
    attention_mask: Optional[torch.Tensor] = None


class Qwen3VLForEmbedding(Qwen3VLPreTrainedModel):
    _checkpoint_conversion_mapping = {}
    accepts_loss_kwargs = False
    config_class = Qwen3VLConfig
    config: Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3VLModel(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    @property
    def language_model(self):
        return self.model.language_model

    @property
    def visual(self):
        return self.model.visual

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> Qwen3VLForEmbeddingOutput:
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )
        return Qwen3VLForEmbeddingOutput(last_hidden_state=outputs.last_hidden_state, attention_mask=attention_mask)


def build_processor(model_name_or_path: str):
    processor = Qwen3VLProcessor.from_pretrained(model_name_or_path, padding_side="right")
    if getattr(processor.tokenizer, "pad_token", None) is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return processor


def punctuate_instruction(instruction: str) -> str:
    instruction = instruction.strip()
    if instruction and not unicodedata.category(instruction[-1]).startswith("P"):
        instruction += "."
    return instruction


def format_model_input(item: dict[str, Any], default_instruction: str) -> list[dict[str, Any]]:
    instruction = punctuate_instruction(str(item.get("instruction") or default_instruction))
    content: list[dict[str, Any]] = []
    image = item.get("image")
    if image:
        image_content = str(image)
        if not image_content.startswith(("http://", "https://", "oss", "file://")):
            image_content = "file://" + image_content
        content.append({"type": "image", "image": image_content})

    text = str(item.get("text") or "").strip()
    content.append({"type": "text", "text": text or "NULL"})
    return [
        {"role": "system", "content": [{"type": "text", "text": instruction}]},
        {"role": "user", "content": content},
    ]


def preprocess_inputs(
    processor,
    items: list[dict[str, Any]],
    max_length: int,
    default_instruction: str,
    input_template: str = "chat",
) -> dict[str, torch.Tensor]:
    if input_template == "evaluator":
        texts = []
        for item in items:
            instruction = str(item.get("instruction") or default_instruction).strip()
            text = str(item.get("text") or "").strip() or "NULL"
            texts.append(f"<Instruct>: {instruction}\n<Text>: {text}")
        return processor.tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )

    conversations = [format_model_input(item, default_instruction=default_instruction) for item in items]
    text = processor.apply_chat_template(conversations, add_generation_prompt=True, tokenize=False)
    try:
        images, video_inputs, video_kwargs = process_vision_info(
            conversations,
            image_patch_size=16,
            return_video_metadata=True,
            return_video_kwargs=True,
        )
    except TypeError:
        vision_result = process_vision_info(conversations, return_video_kwargs=True)
        if len(vision_result) == 3:
            images, video_inputs, video_kwargs = vision_result
        else:
            images, video_inputs = vision_result
            video_kwargs = {}
    if video_inputs is not None:
        if video_inputs and isinstance(video_inputs[0], tuple):
            videos, video_metadata = zip(*video_inputs)
            videos = list(videos)
            video_metadata = list(video_metadata)
        else:
            videos = video_inputs
            video_metadata = None
    else:
        videos, video_metadata = None, None
        video_kwargs = {}

    return processor(
        text=text,
        images=images,
        videos=videos,
        video_metadata=video_metadata,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
        **video_kwargs,
    )


def extract_embedding_from_output(out: Any, attention_mask: torch.Tensor) -> torch.Tensor:
    tensor = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
    if tensor.dim() == 2:
        emb = tensor
    elif tensor.dim() == 3:
        emb = last_token_pool(tensor, attention_mask)
    else:
        raise RuntimeError(f"Unsupported embedding tensor shape: {tuple(tensor.shape)}")
    return F.normalize(emb, p=2, dim=-1)


def encode(
    model,
    processor,
    items: list[dict[str, Any]],
    max_length: int,
    device: torch.device,
    instruction: str,
    input_template: str = "chat",
) -> torch.Tensor:
    encoded = preprocess_inputs(
        processor,
        items,
        max_length=max_length,
        default_instruction=instruction,
        input_template=input_template,
    )
    encoded = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in dict(encoded).items()}
    out = model(**encoded)
    return extract_embedding_from_output(out, encoded["attention_mask"])


def card_text(card: dict[str, Any], max_schema_chars: int = 8000) -> str:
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
    pieces = []
    if content:
        pieces.append(f"{label}: {content}")
    keywords = card.get("keywords") or []
    if isinstance(keywords, list) and keywords:
        pieces.append("keywords: " + ", ".join(str(x) for x in keywords[:80] if str(x).strip()))
    caption = str(card.get("image_caption") or "").strip()
    if caption:
        pieces.append(f"skill_summary_image: {caption}")
    return "\n".join(pieces).strip() or "NULL"


def card_to_model_input(card: dict[str, Any], instruction: str, max_schema_chars: int) -> dict[str, Any]:
    image = str(card.get("image_overview") or "").strip()
    if image and not Path(image).exists():
        image = ""
    item = {"text": card_text(card, max_schema_chars=max_schema_chars), "instruction": instruction}
    if image:
        item["image"] = image
    return item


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


def score_pairs(model, processor, pairs: list[dict[str, Any]], args: argparse.Namespace, device: torch.device) -> torch.Tensor:
    tokenizer = processor.tokenizer
    token_yes = tokenizer.convert_tokens_to_ids("yes")
    token_no = tokenizer.convert_tokens_to_ids("no")
    if token_yes is None or token_no is None or token_yes == tokenizer.unk_token_id or token_no == tokenizer.unk_token_id:
        raise ValueError("Tokenizer must contain yes/no tokens for reranker scoring.")
    messages_batch = [build_messages(pair, args) for pair in pairs]
    texts = [
        processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + "<think>\n\n</think>\n\n"
        for messages in messages_batch
    ]
    has_image = any(pair.get("query_image") or pair.get("doc_image") for pair in pairs)
    if has_image:
        from qwen_vl_utils import process_vision_info

        try:
            images, videos, video_kwargs = process_vision_info(
                messages_batch,
                image_patch_size=16,
                return_video_kwargs=True,
                return_video_metadata=True,
            )
        except TypeError:
            vision_result = process_vision_info(
                messages_batch,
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
        inputs = processor(
            text=texts,
            images=images,
            videos=videos,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
            **video_kwargs,
        )
    else:
        inputs = processor(
            text=texts,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
    logits = model(**inputs).logits[:, -1, :]
    return logits[:, token_yes] - logits[:, token_no]
