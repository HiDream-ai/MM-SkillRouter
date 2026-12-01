from __future__ import annotations
import unicodedata
from dataclasses import dataclass
from typing import Any, Optional
import torch
import torch.nn.functional as F
from qwen_vl_utils.vision_process import process_vision_info
from transformers.modeling_outputs import ModelOutput
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLConfig, Qwen3VLModel, Qwen3VLPreTrainedModel
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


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
        if isinstance(image, dict):
            image_content = dict(image)
            image_source = image_content.get("image") or image_content.get("image_url")
            if image_source is None:
                raise ValueError("image dict must contain either image or image_url")
            image_source = str(image_source)
            if not image_source.startswith(("http://", "https://", "oss", "file://")):
                image_source = "file://" + image_source
            image_content["image"] = image_source
        else:
            image_source = str(image)
            if not image_source.startswith(("http://", "https://", "oss", "file://")):
                image_source = "file://" + image_source
            image_content = {"image": image_source}
        content.append({"type": "image", **image_content})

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

    encoded = processor(
        text=text,
        images=images,
        videos=videos,
        video_metadata=video_metadata,
        truncation=False,
        padding=True,
        return_tensors="pt",
        **video_kwargs,
    )
    if max_length > 0:
        sequence_lengths = encoded["attention_mask"].sum(dim=1)
        too_long = [
            (index, int(length))
            for index, length in enumerate(sequence_lengths.tolist())
            if length > max_length
        ]
        if too_long:
            raise ValueError(
                "Encoded multimodal sequence exceeds --max_length, and safely "
                "truncating expanded image/video tokens is not supported. "
                f"max_length={max_length}, offending_samples={too_long}. "
                "Increase --max_length or reduce the configured text/image limits."
            )
    return encoded


def extract_embedding_from_output(out: Any, attention_mask: torch.Tensor) -> torch.Tensor:
    tensor = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
    if tensor.dim() == 2:
        emb = tensor
    elif tensor.dim() == 3:
        emb = last_token_pool(tensor, attention_mask)
    else:
        raise RuntimeError(f"Unsupported embedding tensor shape: {tuple(tensor.shape)}")
    return F.normalize(emb, p=2, dim=-1)


@torch.inference_mode()
def encode_items(
    model,
    processor,
    items: list[dict[str, Any]],
    max_length: int,
    device: torch.device,
    instruction: str,
    input_template: str,
    batch_size: int,
) -> torch.Tensor:
    batches: list[torch.Tensor] = []
    for start in range(0, len(items), batch_size):
        encoded = preprocess_inputs(
            processor,
            items[start : start + batch_size],
            max_length=max_length,
            default_instruction=instruction,
            input_template=input_template,
        )
        encoded = {
            key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in dict(encoded).items()
        }
        out = model(**encoded)
        emb = extract_embedding_from_output(out, encoded["attention_mask"])
        batches.append(emb.detach().cpu())
    return torch.cat(batches, dim=0)
