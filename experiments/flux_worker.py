"""Private FLUX 3 Klein worker. Run one instance per GPU, behind an SSH socket."""

import base64
import fcntl
import io
import logging
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
lock = threading.Lock()
log = logging.getLogger("uvicorn.error")
SIDE = 768
LOW_VRAM = os.environ.get("MEMDEX_FLUX_LOW_VRAM") == "1"
LOW_VRAM_LIMIT = 4352 * 1024**2
MAX_IMAGES = 2
MAX_BYTES = 1 << 20
MAX_BASE64 = 4 * ((MAX_BYTES + 2) // 3)


class Render(BaseModel):
    prompt: str = Field(min_length=3, max_length=1536)
    seed: int = Field(
        default_factory=lambda: secrets.randbits(63), strict=True, ge=0, lt=2**63
    )
    images: list[Annotated[str, Field(min_length=4, max_length=MAX_BASE64)]] = Field(
        default_factory=list, max_length=MAX_IMAGES
    )


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    # FastAPI's default validation response includes the rejected input.
    return Response(status_code=422, headers={"Cache-Control": "no-store"})


def decode_reference(encoded, side):
    """Keep condition tokens bounded and avoid cropping to the VAE grid."""
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > MAX_BYTES:
            raise ValueError
        with Image.open(io.BytesIO(raw), formats=["JPEG"]) as source:
            if max(source.size) > 1024:
                raise ValueError
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (ValueError, OSError, Image.DecompressionBombError):
        raise HTTPException(422, "Invalid reference image") from None
    image.thumbnail((side, side), Image.Resampling.LANCZOS)
    canvas = tuple(max(64, (n + 15) // 16 * 16) for n in image.size)
    if image.size == canvas:
        return image
    padded = Image.new("RGB", canvas, image.getpixel((0, 0)))
    padded.paste(
        image, ((canvas[0] - image.width) // 2, (canvas[1] - image.height) // 2)
    )
    return padded


def load_pipeline(root):
    import torch
    from diffusers import ComponentsManager, ModularPipeline

    manager = ComponentsManager()
    blocks = ModularPipeline.from_pretrained(str(root)).blocks
    blocks.sub_blocks.pop("prompt_upsampler", None)
    pipe = blocks.init_pipeline(str(root), components_manager=manager)
    dtype = torch.float16 if LOW_VRAM else torch.bfloat16
    pipe.load_components(dtype={"vae": torch.float32, "default": dtype})
    if LOW_VRAM:
        stream_layers(pipe)
    else:
        manager.enable_auto_cpu_offload(device="cuda")
    return pipe, manager


def stream_layers(pipe):
    """Run on a Turing card without fitting a whole transformer in VRAM."""
    import torch
    from accelerate import cpu_offload

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    cpu_offload(pipe.text_encoder, execution_device=device)
    pipe.vae.to(device)
    transformer = pipe.transformer

    class WideProjection(torch.nn.Linear):
        """Store FP16 weights but keep outputs above the FP16 limit of 65504."""

        def __init__(self, layer):
            if layer.bias is not None:
                raise ValueError("Expected a bias-free FLUX projection")
            super().__init__(
                layer.in_features,
                layer.out_features,
                bias=False,
                device="meta",
                dtype=layer.weight.dtype,
            )
            self.weight = layer.weight

        def forward(self, x):
            y = torch.mm(
                x.reshape(-1, self.in_features),
                self.weight.t(),
                out_dtype=torch.float32,
            )
            return y.reshape(*x.shape[:-1], self.out_features)

    # Keep residuals in FP32 through the gate and sum. Normalized values
    # can safely return to half precision for attention and feed-forward.
    transformer.context_embedder = WideProjection(transformer.context_embedder)
    transformer.norm_out.register_forward_hook(lambda module, args, value: value.half())
    for block in [
        *transformer.mode_blocks["image"],
        *transformer.mode_blocks["image_cond"],
        *transformer.txt_mode_blocks,
        *transformer.single_transformer_blocks,
    ]:
        block.ff.linear_out = WideProjection(block.ff.linear_out)
        block.norm.register_forward_hook(lambda module, args, value: value.half())
    # Diffusers traces one fixed prefetch order on first inference. Keep the
    # optional reference branch out of that trace, so requests with and without
    # images can alternate regardless of which request arrived first.
    conditional = [
        (modules, modules.pop("image_cond"))
        for modules in (
            transformer.early_stream_modulations,
            transformer.single_stream_modulations,
            transformer.x_embedders,
            transformer.mode_blocks,
        )
    ]
    transformer.enable_group_offload(
        onload_device=device,
        offload_device=torch.device("cpu"),
        offload_type="leaf_level",
        use_stream=True,
    )
    for modules, branch in conditional:
        cpu_offload(branch, execution_device=device)
        modules["image_cond"] = branch


def space():
    import torch

    # Ignore our own cache. Leave the device alone if another job has moved in.
    free, _ = torch.cuda.mem_get_info()
    required = LOW_VRAM_LIMIT if LOW_VRAM else 14 * 1024**3
    return free + torch.cuda.memory_reserved() >= required


@app.get("/health")
def health():
    busy = lock.locked()
    return {
        "size": SIDE,
        "busy": busy,
        "available": busy or space(),
        "max_images": MAX_IMAGES,
        "supports_seed": True,
    }


def release_idle():
    """Keep the pipeline hot during bursts, then return GPU RAM to the shared host."""
    import torch

    while True:
        time.sleep(5)
        with lock:
            if app.state.finished and time.monotonic() - app.state.finished >= 60:
                for hook in app.state.manager.model_hooks:
                    hook.offload()
                torch.cuda.empty_cache()
                app.state.finished = 0
                log.info("Idle, FLUX components returned to CPU")


@app.post("/render")
def render(data: Render):
    import numpy as np
    import torch

    if not lock.acquire(timeout=4):
        raise HTTPException(429)
    try:
        if not space():
            raise HTTPException(503)
        kwargs = {}
        if data.images:
            side = 512 if len(data.images) == 1 else 384
            kwargs["image"] = [decode_reference(item, side) for item in data.images]
        t = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        # Fail before committing a result if non-finite pixels would be
        # silently converted to black during float -> uint8 conversion.
        with torch.inference_mode(), np.errstate(invalid="raise"):
            image = app.state.pipe(
                prompt=data.prompt,
                height=SIDE,
                width=SIDE,
                output="images",
                generator=torch.Generator().manual_seed(data.seed),
                **kwargs,
            )[0]
        if image.size != (SIDE, SIDE) or image.getbbox() is None:
            raise RuntimeError("Unexpected size")
        buf = io.BytesIO()
        image.convert("RGB").save(buf, "PNG", compress_level=3)
        log.info(
            "Rendered %d in %.2fs, peak allocated %.0f MiB, reserved %.0f MiB",
            SIDE,
            time.monotonic() - t,
            torch.cuda.max_memory_allocated() / 2**20,
            torch.cuda.max_memory_reserved() / 2**20,
        )
        headers = {"Cache-Control": "no-store"}
        if "seed" in data.model_fields_set:
            headers["X-Memdex-Seed"] = str(data.seed)
        return Response(buf.getvalue(), media_type="image/png", headers=headers)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - prevent pipeline errors leaking prompts
        # Some pipeline exception messages contain user input.
        log.error("Render failure (%s)", type(exc).__name__)
        raise HTTPException(503) from None
    finally:
        app.state.finished = time.monotonic()
        lock.release()


def main():
    os.umask(0o077)
    socket = Path(os.environ["MEMDEX_FLUX_SOCKET"])
    socket.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if socket.parent.is_symlink() or socket.parent.stat().st_mode & 0o077:
        raise RuntimeError("Use a private socket directory")
    root = Path(os.environ["MEMDEX_FLUX_MODEL"]).resolve()
    # The A4000 is shared with the benchmark. The optional Quadro worker
    # runs on a separate device with its own single-instance lock.
    lock_name = "device-low-vram.lock" if LOW_VRAM else "device.lock"
    with (root.parent / lock_name).open("a") as device:
        fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import torch

        # The primary starts with CPU weights, so it can serve /health while
        # another job occupies the A4000. The fallback moves its VAE immediately.
        if torch.cuda.device_count() != 1 or (LOW_VRAM and not space()):
            raise RuntimeError("Select one suitable GPU with CUDA_VISIBLE_DEVICES")
        if LOW_VRAM:
            _, total = torch.cuda.mem_get_info()
            torch.cuda.set_per_process_memory_fraction(LOW_VRAM_LIMIT / total)
        log_name = torch.cuda.get_device_name()
        print(f"Loading FLUX 3 Klein on {log_name}", flush=True)
        app.state.pipe, app.state.manager = load_pipeline(root)
        app.state.finished = 0
        if not LOW_VRAM:
            threading.Thread(target=release_idle, daemon=True).start()
        uvicorn.run(
            app,
            uds=str(socket),
            access_log=False,
            proxy_headers=False,
            server_header=False,
            ws="none",
            timeout_keep_alive=10,
        )


if __name__ == "__main__":
    main()
