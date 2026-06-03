# Ideogram 4 NF4 Modal Endpoint Documentation

## Overview

This service hosts the `ideogram-ai/ideogram-4-nf4` text-to-image model on Modal behind an asynchronous HTTP API.

## Base URL

| Tier | Description | Base URL |
|------|-------------|----------|
| H100 | Hopper GPU endpoint for Ideogram 4 NF4 | `https://mariecoderinc--ideogram-4-nf4-inference-ideogram-web.modal.run` |

The endpoint is produced by the Modal app name `ideogram-4-nf4-inference` and web function name `ideogram_web`. GPU work is handled by the `IdeogramInference` class.

## Usage

### Submit a Job

```bash
curl -X POST "https://mariecoderinc--ideogram-4-nf4-inference-ideogram-web.modal.run/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A cinematic mountain lake at sunrise, soft mist, detailed reflections",
    "model": "ideogram-4-nf4",
    "width": 1024,
    "height": 1024,
    "sampler_preset": "V4_DEFAULT_20"
  }'
```

### Poll a Job

```bash
curl "https://mariecoderinc--ideogram-4-nf4-inference-ideogram-web.modal.run/result/{job_id}"
```

Completed jobs return PNG bytes directly from the fast, in-memory `modal.Dict` cache. Queued, generating, and failed jobs return JSON status. If the image bytes are not present in the in-memory dictionary, the API falls back to reloading the Hugging Face cache volume and reading the fallback file `/root/.cache/huggingface/{job_id}.png`.

### Optimization & Speed Enhancements

The generation endpoint is optimized for high-throughput and low-latency performance:
- **In-Memory Image Transfer**: Image bytes are stored directly inside the shared `modal.Dict` workspace. This completely avoids blocking on slow Hugging Face Volume cache writes (`model_cache.commit()`) during generation and subsequent reloads (`model_cache.reload()`) on the web node, saving 1.5s - 3.5s per request.
- **Single-Pass Inference**: The image quality gate checking and retry logic have been removed. Generation now runs in a single, streamlined inference pass for maximum execution speed.

## Request Fields

| Field | Type | Required | Default | Notes |
|-------|------|----------|---------|-------|
| `prompt` | string | Yes | none | Text prompt for image generation. |
| `model` | string | No | `ideogram-4-nf4` | Only `ideogram-4-nf4` is valid. |
| `width` / `height` | integer | No | `1024` | Must be multiples of 16 from 256 through 2048. Aspect ratios may not exceed 6:1. |
| `sampler_preset` | string | No | `V4_DEFAULT_20` | One of `V4_QUALITY_48`, `V4_DEFAULT_20`, `V4_TURBO_12`. |
| `steps` | integer | No | null | Optional override. If supplied, the preset guidance schedule is not used. |
| `cfg` | number | No | null | Optional constant guidance override. |
| `aspect_ratio` | string | No | null | Compatibility field for migrated clients. Used only when width and height are omitted. |
| `base_resolution` | integer | No | null | Accepted for compatibility. |
| `seed` | integer | No | null | Enables deterministic generation. |
| `negative_prompt`, `scheduler`, `pag_scale`, `sag_scale` | mixed | No | null | Accepted for compatibility but ignored by Ideogram 4 NF4. |

## Deploy

The Hugging Face repository is gated. Accept access for `ideogram-ai/ideogram-4-nf4`, then create the Modal secret before warming or deploying:

```bash
modal secret create --force huggingface-token \
  HF_TOKEN=<your-hugging-face-token> \
  HUGGING_FACE_HUB_TOKEN=<your-hugging-face-token>
```

Warm the persistent Hugging Face cache volume, then deploy the endpoint:

```bash
modal run modal_ideogram.py::warm_cache
modal deploy modal_ideogram.py --strategy recreate
```

The deployment is configured for `GPU_TYPE = "H100"` in `config.py`.

## Smoke Test

```bash
python test_inference.py
```

The smoke test writes `test_output_ideogram_4_nf4.png` when the deployed endpoint returns an image.

## Python Client

```python
import modal

Model = modal.Cls.lookup("ideogram-4-nf4-inference", "IdeogramInference")
Model().process_job.remote(
    job_id="test-job",
    input_data={
        "prompt": "A cat holding a sign that says hello world",
        "model": "ideogram-4-nf4",
        "width": 1024,
        "height": 1024,
        "sampler_preset": "V4_DEFAULT_20",
    },
)
```
