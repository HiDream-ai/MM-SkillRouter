from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText, AutoProcessor
except Exception:
    AutoModelForImageTextToText = None  # type: ignore[assignment]
    AutoProcessor = None  # type: ignore[assignment]


@dataclass
class Qwen3Config:
    model_path: str = "Qwen/Qwen3.6-27B-FP8"
    max_new_tokens: int = 4096
    temperature: float = 0.0
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    device_map: str = "auto"
    torch_dtype: str = "auto"
    max_memory_gpu: Optional[str] = None
    max_memory_cpu: Optional[str] = "96GiB"
    trust_remote_code: bool = False
    loader: str = "auto"  # auto | image-text-to-text | causal-lm
    attn_implementation: Optional[str] = None
    enable_thinking: bool = False


def _looks_like_qwen36(model_path: str, model_type: str) -> bool:
    name = model_path.lower()
    mtype = (model_type or "").lower()
    return "qwen3.6" in name or "image-text-to-text" in name or "qwen3_5" in mtype


def _first_model_device(model: torch.nn.Module) -> torch.device:
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _apply_chat_template(obj, messages, **kwargs) -> str:
    try:
        return obj.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return obj.apply_chat_template(messages, **kwargs)


class LocalQwen3:
    def __init__(self, cfg: Qwen3Config):
        self.cfg = cfg
        self.loader_used = cfg.loader

        common_kwargs = {
            "torch_dtype": cfg.torch_dtype,
            "device_map": cfg.device_map,
            "trust_remote_code": cfg.trust_remote_code,
            "low_cpu_mem_usage": True,
        }
        if cfg.attn_implementation:
            common_kwargs["attn_implementation"] = cfg.attn_implementation
        if cfg.max_memory_gpu:
            common_kwargs["max_memory"] = {0: cfg.max_memory_gpu, "cpu": cfg.max_memory_cpu or "96GiB"}

        if cfg.loader == "auto":
            hf_cfg = AutoConfig.from_pretrained(cfg.model_path, trust_remote_code=cfg.trust_remote_code)
            model_type = getattr(hf_cfg, "model_type", "")
            self.loader_used = "image-text-to-text" if _looks_like_qwen36(cfg.model_path, model_type) else "causal-lm"

        if self.loader_used == "image-text-to-text":
            if AutoProcessor is None or AutoModelForImageTextToText is None:
                raise RuntimeError(
                    "Your transformers version does not provide AutoProcessor/AutoModelForImageTextToText. "
                    "Install a recent transformers build."
                )
            self.processor = AutoProcessor.from_pretrained(cfg.model_path, trust_remote_code=cfg.trust_remote_code)
            self.tokenizer = getattr(self.processor, "tokenizer", None)
            if self.tokenizer is None:
                self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=cfg.trust_remote_code)
            self.model = AutoModelForImageTextToText.from_pretrained(cfg.model_path, **common_kwargs)

        elif self.loader_used == "causal-lm":
            self.processor = None
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=cfg.trust_remote_code)
            self.model = AutoModelForCausalLM.from_pretrained(cfg.model_path, **common_kwargs)

        else:
            raise ValueError(f"Unsupported Qwen3 loader: {cfg.loader}")

        if getattr(self.tokenizer, "pad_token_id", None) is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        try:
            self.tokenizer.padding_side = "left"
        except Exception:
            pass

        self.model.eval()
        self.input_device = _first_model_device(self.model)

    def _build_messages(self, system: str, user: str):
        system = (
            system.strip()
            + "\n/no_think\n"
            + "Return JSON only. Do not output reasoning, analysis, markdown, or code fences."
        )
        user = user.strip() + "\n\n/no_think\nReturn only the JSON object."
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _build_generate_kwargs(self) -> dict:
        do_sample = self.cfg.temperature is not None and self.cfg.temperature > 0
        generate_kwargs = {
            "max_new_tokens": self.cfg.max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": self.cfg.repetition_penalty,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if do_sample:
            generate_kwargs["temperature"] = self.cfg.temperature
            generate_kwargs["top_p"] = self.cfg.top_p
            if self.cfg.top_k is not None:
                generate_kwargs["top_k"] = self.cfg.top_k
            if self.cfg.min_p and self.cfg.min_p > 0:
                generate_kwargs["min_p"] = self.cfg.min_p
        return generate_kwargs

    @torch.inference_mode()
    def chat(self, system: str, user: str) -> str:
        return self.batch_chat([(system, user)])[0]

    @torch.inference_mode()
    def batch_chat(self, conversations: Sequence[Tuple[str, str]]) -> List[str]:
        if not conversations:
            return []

        texts: List[str] = []
        for system, user in conversations:
            messages = self._build_messages(system, user)
            if self.loader_used == "image-text-to-text" and self.processor is not None:
                text = _apply_chat_template(
                    self.processor,
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.cfg.enable_thinking,
                )
            else:
                text = _apply_chat_template(
                    self.tokenizer,
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.cfg.enable_thinking,
                )
            texts.append(text)

        if self.loader_used == "image-text-to-text" and self.processor is not None:
            inputs = self.processor(text=texts, return_tensors="pt", padding=True).to(self.input_device)
        else:
            inputs = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.input_device)

        input_len = inputs["input_ids"].shape[-1]
        outputs = self.model.generate(**inputs, **self._build_generate_kwargs())

        decoded: List[str] = []
        for row in outputs:
            gen = row[input_len:]
            decoded.append(self.tokenizer.decode(gen, skip_special_tokens=True).strip())
        return decoded

    def unload(self) -> None:
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "processor"):
            del self.processor
        if hasattr(self, "tokenizer"):
            del self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
