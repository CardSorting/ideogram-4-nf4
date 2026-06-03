from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Optional, Literal

import config

SamplerPreset = Literal["V4_QUALITY_48", "V4_DEFAULT_20", "V4_TURBO_12"]
AspectRatio = Literal["1:2", "9:16", "2:3", "3:4", "1:1", "4:3", "3:2", "16:9", "2:1"]

class InferenceParams(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: Literal["ideogram-4-nf4"] = config.MODEL_ID
    width: Optional[int] = Field(None, ge=config.MIN_DIMENSION, le=config.MAX_DIMENSION)
    height: Optional[int] = Field(None, ge=config.MIN_DIMENSION, le=config.MAX_DIMENSION)
    sampler_preset: SamplerPreset = config.DEFAULT_SAMPLER_PRESET
    steps: Optional[int] = Field(None, ge=1, le=100)
    cfg: Optional[float] = Field(None, ge=0.0, le=20.0)

    # Compatibility fields for clients migrated from Lens.
    base_resolution: Optional[int] = Field(None, ge=config.MIN_DIMENSION, le=config.MAX_DIMENSION)
    aspect_ratio: Optional[AspectRatio] = None

    # Accepted for backend compatibility but not used by Ideogram 4 NF4.
    negative_prompt: str = ""
    scheduler: REDACTED_SECRET = None
    pag_scale: Optional[float] = Field(None, ge=0.0, le=10.0)
    sag_scale: Optional[float] = Field(None, ge=0.0, le=10.0)

    @field_validator("width", "height", mode="after")
    @classmethod
    def must_be_multiple_of_16(cls, v):
        if v is not None and v % config.DIMENSION_MULTIPLE != 0:
            raise ValueError("Dimensions must be a multiple of 16")
        return v

    @model_validator(mode="after")
    def validate_dimensions(self):
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height must be supplied together")
        if self.width and self.height:
            ratio = max(self.width / self.height, self.height / self.width)
            if ratio > 6:
                raise ValueError("Ideogram 4 supports aspect ratios up to 6:1")
        return self

class JobInput(InferenceParams):
    """Input for async job submission."""
    webhook_url: REDACTED_SECRET = None
    seed: Optional[int] = None

class JobStatus(BaseModel):
    """Enum-like status for jobs."""
    status: Literal["queued", "generating", "completed", "failed"]

class JobStatusData(JobStatus):
    """Response for job status polling."""
    job_id: str
    updated_at: float
    error: REDACTED_SECRET = None

class JobSubmitResponse(BaseModel):
    """Response for job submission."""
    job_id: str
    status: Literal["queued"] = "queued"
