import time
import uuid

import modal
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

import config
import engine
import models
from logger import log

image = engine.build_image()

app = modal.App(config.MODAL_APP_NAME)

model_cache = modal.Volume.from_name(config.MODEL_CACHE_VOLUME, create_if_missing=True)
jobs = modal.Dict.from_name(config.JOBS_DICT_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-token")


@app.function(
    image=image,
    secrets=[hf_secret],
    volumes={"/root/.cache/huggingface": model_cache},
    timeout=3600,
)
def cache_model():
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=config.MODEL_REPO)
    model_cache.commit()


@app.cls(
    gpu=config.GPU_TYPE,
    image=image,
    secrets=[hf_secret],
    volumes={"/root/.cache/huggingface": model_cache},
    max_containers=1,
    scaledown_window=300,
    startup_timeout=1200,
    enable_memory_snapshot=False,
)
class IdeogramInference:
    @modal.enter()
    def setup(self):
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

        use_hopper_mxfp4 = config.GPU_TYPE.upper().startswith(("H100", "H200", "B200"))
        log.info(f"[{config.GPU_TYPE}] Initializing IdeogramEngine...")
        self.engine = engine.IdeogramEngine(semaphore_limit=1, h100_optimizations=use_hopper_mxfp4)

        engine.log_resource_usage("Container-Startup")

    @modal.method()
    def process_job(self, job_id: str, input_data: models.JobInput, **kwargs):
        jobs[job_id] = {"status": "generating", "updated_at": time.time(), "job_id": job_id}
        try:
            image_bytes = self.engine.generate(
                prompt=input_data.prompt,
                steps=input_data.steps,
                cfg=input_data.cfg,
                sampler_preset=input_data.sampler_preset,
                aspect_ratio=input_data.aspect_ratio,
                width=input_data.width,
                height=input_data.height,
                seed=input_data.seed,
            )

            # Store the image bytes in-memory in the jobs dictionary
            jobs[job_id] = {
                "status": "completed",
                "image": image_bytes,
                "updated_at": time.time(),
                "job_id": job_id
            }

            try:
                output_path = f"{job_id}.png"
                with open(f"/root/.cache/huggingface/{output_path}", "wb") as f:
                    f.write(image_bytes)
            except Exception as e:
                log.warning(f"[Worker] Failed to write image copy to disk: {e}")

            return image_bytes
        except Exception as e:
            log.error(f"[Worker] Job {job_id} failed: {e}")
            import traceback

            traceback.print_exc()
            jobs[job_id] = {"status": "failed", "error": str(e), "updated_at": time.time(), "job_id": job_id}


@app.function(
    image=image,
    secrets=[hf_secret],
    volumes={"/root/.cache/huggingface": model_cache},
    timeout=300,
)
@modal.asgi_app()
def ideogram_web():
    web_app = FastAPI(
        title=f"Ideogram 4 NF4 {config.GPU_TYPE} Service",
        description=f"Async API for {config.MODEL_REPO} [{config.GPU_TYPE}]",
    )
    web_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @web_app.get("/ping")
    async def ping():
        return "pong"

    @web_app.get("/", response_class=HTMLResponse)
    async def status_page():
        return f"<html><body><h1>Ideogram 4 NF4 {config.GPU_TYPE} Service</h1><p>Status: Online</p></body></html>"

    @web_app.post("/generate", status_code=202)
    async def generate_async(item: models.JobInput):
        job_id = str(uuid.uuid4())
        await jobs.put.aio(job_id, {"status": "queued", "updated_at": time.time(), "job_id": job_id})
        await IdeogramInference().process_job.spawn.aio(job_id, item)
        return models.JobSubmitResponse(job_id=job_id, status="queued")

    @web_app.get("/result/{job_id}")
    @web_app.get("/jobs/{job_id}")
    async def get_job_result(job_id: str):
        job_data = await jobs.get.aio(job_id)
        if not job_data:
            raise HTTPException(status_code=404)
        if job_data["status"] == "completed":
            image_bytes = job_data.get("image")
            if image_bytes:
                return Response(content=image_bytes, media_type="image/png")
            try:
                try:
                    await model_cache.reload.aio()
                except RuntimeError:
                    pass
                with open(f"/root/.cache/huggingface/{job_id}.png", "rb") as f:
                    return Response(content=f.read(), media_type="image/png")
            except FileNotFoundError:
                return JSONResponse(content=job_data)
        return JSONResponse(content=job_data)

    return web_app


@app.local_entrypoint()
def warm_cache():
    """Download Ideogram 4 NF4 into the Modal Hugging Face cache volume."""
    cache_model.remote()
    print(f"Cached {config.MODEL_REPO} in Modal volume {config.MODEL_CACHE_VOLUME}")
