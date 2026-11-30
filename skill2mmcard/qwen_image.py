from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from diffusers import DiffusionPipeline


@dataclass
class QwenImageConfig:
    model_path: str = "Qwen/Qwen-Image"
    width: int = 1344
    height: int = 768
    num_inference_steps: int = 30
    true_cfg_scale: float = 4.0
    seed: int = 42
    device: str = "cuda"
    torch_dtype: str = "bfloat16"
    enable_cpu_offload: bool = False


class LocalQwenImage:
    def __init__(self, cfg: QwenImageConfig):
        self.cfg = cfg
        dtype = torch.bfloat16 if cfg.torch_dtype == "bfloat16" else torch.float16
        self.pipe = DiffusionPipeline.from_pretrained(cfg.model_path, torch_dtype=dtype)
        if cfg.enable_cpu_offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe = self.pipe.to(cfg.device)
        if hasattr(self.pipe, "enable_vae_tiling"):
            self.pipe.enable_vae_tiling()
        if hasattr(self.pipe, "enable_vae_slicing"):
            self.pipe.enable_vae_slicing()

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        out_path: str | Path,
        negative_prompt: str = "readable text, tiny text, fake UI, watermark, logo, clutter, low contrast, blurry",
        seed: Optional[int] = None,
    ) -> Path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        use_seed = self.cfg.seed if seed is None else int(seed)
        generator = torch.Generator(device=self.cfg.device).manual_seed(use_seed)
        kwargs = dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=self.cfg.width,
            height=self.cfg.height,
            num_inference_steps=self.cfg.num_inference_steps,
            generator=generator,
        )
        try:
            image = self.pipe(true_cfg_scale=self.cfg.true_cfg_scale, **kwargs).images[0]
        except TypeError:
            image = self.pipe(**kwargs).images[0]
        image.save(out_path)
        return out_path

    def unload(self) -> None:
        del self.pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
