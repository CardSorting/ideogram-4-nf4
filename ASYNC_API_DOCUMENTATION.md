# Async Image Generation API (Ideogram 4 NF4)

This workspace supports `ideogram-ai/ideogram-4-nf4`. Clients submit a generation request, receive a `job_id`, then poll until the generated PNG is available.

## Base URL

`https://mariecoderinc--ideogram-4-nf4-inference-ideogram-web.modal.run`

There is no authentication layer in the current FastAPI app. CORS is open for browser clients.

## Model

| Model ID | Hugging Face repository |
|----------|--------------------------|
| `ideogram-4-nf4` | `ideogram-ai/ideogram-4-nf4` |

The request body must omit `model` or set it to `"ideogram-4-nf4"`. Any other value is rejected by schema validation.

## Behavior Notes

- Jobs are stored in Modal state and generated in the background by the `IdeogramInference` worker.
- Completed images are stored in-memory in the `modal.Dict` store (`jobs[job_id]["image"]`) for low-latency retrieval and returned directly as raw PNG bytes, bypassing slow volume synchronization steps.
- As a secondary fallback, a copy of the generated image is written to the persistent Hugging Face cache volume (`/root/.cache/huggingface/{job_id}.png`).
- Image generation is optimized for maximum speed using single-pass inference. The image quality gate assessments and retry loops have been completely removed.
- Defaults are `width=1024`, `height=1024`, and `sampler_preset="V4_DEFAULT_20"`.
- `steps` and `cfg` are optional overrides. If either is supplied, the worker uses constant guidance instead of a named sampler preset.
- `base_resolution`, `aspect_ratio`, `negative_prompt`, `scheduler`, `pag_scale`, and `sag_scale` are accepted for migration compatibility.
- The Hugging Face repository is gated. Accept the model terms on Hugging Face and configure the `huggingface-token` Modal secret before warming or deploying.

## Backend Integration

Use a dedicated model ID and endpoint:

```ts
export const MODEL_IDS = {
    IDEOGRAM_4_NF4: 'ideogram-4-nf4'
} as const;

export const MODEL_ENDPOINTS = {
    [MODEL_IDS.IDEOGRAM_4_NF4]: 'https://mariecoderinc--ideogram-4-nf4-inference-ideogram-web.modal.run'
} as const;

export const MODEL_GENERATION_PARAMS = {
    [MODEL_IDS.IDEOGRAM_4_NF4]: {
        defaultWidth: 1024,
        defaultHeight: 1024,
        samplerPreset: 'V4_DEFAULT_20',
        hiresFix: false
    }
} as const;
```

Example worker request body:

```json
{
  "prompt": "A cinematic mountain lake at sunrise, soft mist, detailed reflections",
  "model": "ideogram-4-nf4",
  "width": 1024,
  "height": 1024,
  "sampler_preset": "V4_DEFAULT_20"
}
```

## Submit Generation Job

`POST {BASE_URL}/generate`

Success response:

```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "queued"
}
```

Invalid request bodies return `422 Unprocessable Entity`.

## Poll Status / Get Result

`GET {BASE_URL}/result/{job_id}`

Alias:

`GET {BASE_URL}/jobs/{job_id}`

Queued or generating response:

```json
{
  "status": "generating",
  "updated_at": 1705512345.123,
  "job_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

Completed jobs return `Content-Type: image/png`.

## Local Smoke Test

```bash
python test_inference.py
```

The smoke test writes `test_output_ideogram_4_nf4.png` when the deployed endpoint returns an image.

## Modal Setup

Create the Hugging Face token secret before warming or deploying:

```bash
modal secret create --force huggingface-token \
  HF_TOKEN=<your-hugging-face-token> \
  HUGGING_FACE_HUB_TOKEN=<your-hugging-face-token>
```

Warm the persistent Hugging Face cache volume:

```bash
modal run modal_ideogram.py::warm_cache
```

Then deploy the endpoint:

```bash
modal deploy modal_ideogram.py --strategy recreate
```
