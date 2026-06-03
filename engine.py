import os
import io
import threading
import gc
import time
from typing import Optional

# Package Imports
from config import (
    DEFAULT_CFG,
    DEFAULT_HEIGHT,
    DEFAULT_SAMPLER_PRESET,
    DEFAULT_WIDTH,
    DIMENSION_MULTIPLE,
    MAX_DIMENSION,
    MIN_DIMENSION,
    MODEL_REPO,
    PRECISION,
    SAMPLER_PRESETS,
    SUPPORTED_ASPECT_RATIOS,
)
from logger import log
from prompt_adapter import prepare_ideogram_prompt

def build_image(python_version="3.12", common_dir=None):
    """
    Standardizes the environment for Ideogram 4 NF4 inference.
    """
    import modal
    if common_dir is None:
        common_dir = os.path.dirname(os.path.abspath(__file__))
    
    return (
        modal.Image.from_registry(f"nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python=python_version)
        .env({
            "TORCH_CUDNN_V8_API_ENABLED": "1", 
            "PYTHONPATH": "/root",
            "REFRESH_TAG": "2026-06-03-ideogram-4-nf4-v1",
            "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor_cache",
            "TRITON_NUM_STAGES": "1",
            "HF_XET_HIGH_PERFORMANCE": "1"
        })
        .apt_install("libgl1", "libglib2.0-0", "git", "ffmpeg")
        .pip_install("numpy", "Cython", "setuptools", "wheel", "packaging", "ninja")
        .pip_install(
            "torch==2.11.0", 
            "torchvision==0.26.0", 
            "transformers>=4.49.0",
            "git+https://github.com/ideogram-oss/ideogram4.git",
            "diffusers>=0.38.0",
            "accelerate>=1.0.0", 
            "einops==0.8.2",
            "safetensors",
            "sentencepiece",
            "pillow",
            "bitsandbytes>=0.49.2",
            "fastapi[standard]",
            "psutil",
            "huggingface_hub>=0.26.0",
            "tokenizers>=0.22.2",
            "hf_transfer",
        )
        .add_local_dir(common_dir, remote_path="/root")
    )

def log_resource_usage(tag: str = ""):
    """Logs current RAM and VRAM usage with structured logging."""
    try:
        import psutil
        import torch
        
        ram = psutil.virtual_memory()
        ram_usage = f"{ram.used / (1024**3):.2f}/{ram.total / (1024**3):.2f} GB ({ram.percent}%)"
        
        vram_status = "N/A"
        if torch.cuda.is_available():
            vram_alloc = torch.cuda.memory_allocated() / (1024**3)
            vram_res = torch.cuda.memory_reserved() / (1024**3)
            vram_status = f"{vram_alloc:.2f}GB alloc / {vram_res:.2f}GB res"
            
        log.info(f"[Telemetry] {tag} | RAM: {ram_usage} | VRAM: {vram_status}")
    except Exception as e:
        log.error(f"[Telemetry] Error logging resources: {e}")

class IdeogramEngine:
    """A focused engine for Ideogram 4 NF4 Diffusers inference."""
    
    def __init__(self, semaphore_limit: int = 1, h100_optimizations: bool = False):
        self.lock = threading.Semaphore(semaphore_limit) 
        self.pipe = None
        self.h100_optimizations = h100_optimizations

    def load_pipeline(self, enable_h100_optimizations: Optional[bool] = None):
        """Load the Ideogram 4 NF4 pipeline from Hugging Face."""
        if enable_h100_optimizations is None:
            enable_h100_optimizations = self.h100_optimizations

        import torch
        
        log.info(">>> IDEOGRAM 4 NF4 ENGINE INITIALIZATION <<<")
        gc.collect()
        torch.cuda.empty_cache()
        
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True 
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        torch.set_float32_matmul_precision("high")

        log_resource_usage("Pre-Load")
        self.torch_dtype = torch.bfloat16 if (PRECISION == "bf16" or enable_h100_optimizations) else torch.float16

        log.info(f"Loading {MODEL_REPO} with Ideogram4Pipeline (DType: {self.torch_dtype})...")
        from ideogram4 import Ideogram4Pipeline, Ideogram4PipelineConfig

        self.pipe = Ideogram4Pipeline.from_pretrained(
            config=Ideogram4PipelineConfig(weights_repo=MODEL_REPO),
            device="cuda",
            dtype=self.torch_dtype,
        )

        log.info("Successfully initialized IdeogramEngine.")
        return "HF"

    def _dimensions_from_request(
        self,
        width: Optional[int],
        height: Optional[int],
        aspect_ratio: REDACTED_SECRET,
    ) -> tuple[int, int]:
        if width and height:
            return width, height

        if not aspect_ratio:
            return DEFAULT_WIDTH, DEFAULT_HEIGHT

        ratio = min(
            SUPPORTED_ASPECT_RATIOS,
            key=lambda supported: abs(self._ratio_value(aspect_ratio) - self._ratio_value(supported)),
        )
        ratio_value = self._ratio_value(ratio)
        if ratio_value >= 1:
            computed_width = DEFAULT_WIDTH
            computed_height = round(DEFAULT_WIDTH / ratio_value)
        else:
            computed_height = DEFAULT_HEIGHT
            computed_width = round(DEFAULT_HEIGHT * ratio_value)
        return self._snap_dimension(computed_width), self._snap_dimension(computed_height)

    @staticmethod
    def _snap_dimension(value: int) -> int:
        snapped = round(value / DIMENSION_MULTIPLE) * DIMENSION_MULTIPLE
        return max(MIN_DIMENSION, min(MAX_DIMENSION, snapped))

    @staticmethod
    def _ratio_value(ratio: str) -> float:
        left, right = ratio.split(":", 1)
        return int(left) / int(right)

    def generate(self, prompt: str, **kwargs) -> bytes:
        """Execute image generation using Ideogram 4 NF4."""

        with self.lock:
            if self.pipe is None:
                self.load_pipeline(enable_h100_optimizations=self.h100_optimizations)

            width, height = self._dimensions_from_request(
                kwargs.get("width"),
                kwargs.get("height"),
                kwargs.get("aspect_ratio"),
            )

            call_kwargs = {
                "height": height,
                "width": width,
            }

            seed = kwargs.get("seed")
            if seed is not None:
                call_kwargs["seed"] = seed

            steps = kwargs.get("steps")
            cfg = kwargs.get("cfg")
            if steps is not None or cfg is not None:
                call_kwargs["num_steps"] = steps or SAMPLER_PRESETS[DEFAULT_SAMPLER_PRESET]["num_steps"]
                call_kwargs["guidance_scale"] = cfg if cfg is not None else DEFAULT_CFG
            else:
                preset = SAMPLER_PRESETS[kwargs.get("sampler_preset") or DEFAULT_SAMPLER_PRESET]
                call_kwargs.update(preset)

            call_kwargs["raise_on_caption_issues"] = False
            log.info("[Inference] Executing Ideogram 4 NF4 generation")
            prepared_prompt = prepare_ideogram_prompt(
                prompt,
                width=width,
                height=height,
                aspect_ratio=kwargs.get("aspect_ratio"),
                variant="default",
            )
            log.info(f"[Inference] Prompt adapter source: {prepared_prompt.source}")
            if prepared_prompt.warnings:
                log.warning(
                    "[Inference] Caption verifier warnings after normalization: "
                    + " | ".join(prepared_prompt.warnings[:5])
                )

            output = self.pipe(prepared_prompt.text, **call_kwargs)
            image = output[0]

            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format='PNG')
            return img_byte_arr.getvalue()


LensEngine = IdeogramEngine
