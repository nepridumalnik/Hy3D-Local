#!/usr/bin/env python3
"""MCP server for the local Hy3D pipeline (Hunyuan3D-2 mini on ComfyUI).

Runs over stdio, so any project can add it with an absolute path:

    {
      "mcp": {
        "hy3d": {
          "type": "local",
          "command": ["<repo>/mcp/.venv/bin/python", "<repo>/mcp/server.py"],
          "environment": {"HY3D_COMFYUI_URL": "http://127.0.0.1:8188"}
        }
      }
    }

Long generations (2-6 min on Apple Silicon) are split into start/status/wait so
that a client timeout never loses a job: ``start_*`` returns a job id, the job
keeps running inside ComfyUI, and ``wait_for_job`` can be called again later.
"""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Annotated

from mcp.server.fastmcp import Context, FastMCP
from pydantic import Field

from hy3d_client import (
    ComfyError,
    GenerationParams,
    Hy3DClient,
    MESH_FORMATS,
    slugify,
)

mcp = FastMCP(
    "hy3d-local",
    instructions=(
        "Local text/image -> 3D asset generation (Hunyuan3D-2 mini in ComfyUI). "
        "Prompts may be Russian: translation runs inside the graph. "
        "A run takes ~2-6 minutes on Apple Silicon, so prefer start_* + wait_for_job "
        "for long jobs, or the blocking generate_3d / generate_3d_from_image helpers. "
        "Pass `destination` (a folder or .glb path inside the calling project) to get "
        "the asset copied out of ComfyUI automatically. Output is geometry only: "
        "no textures on macOS."
    ),
)

Seed = Annotated[int, Field(description="-1 for a random seed; else fixed seed")]
Steps = Annotated[int, Field(description="Mesh diffusion steps (30 default, 50 = HQ)")]
Octree = Annotated[
    int, Field(description="Mesh detail: 256 default, 384/512 for higher quality")
]
MaxFaces = Annotated[int, Field(description="Face budget after decimation, 40000 default")]
Guidance = Annotated[float, Field(description="Classifier-free guidance, 5.5 default")]
Destination = Annotated[
    str | None,
    Field(
        description=(
            "Copy the result here: a directory (keeps ComfyUI filename) or a file "
            "path ending in .glb/.obj/.stl. Absolute path preferred."
        )
    ),
]
OutputFormat = Annotated[
    str, Field(description="Mesh format: glb (default), obj, stl, ply, 3mf")
]
Timeout = Annotated[
    int, Field(description="Seconds to keep polling before returning a timeout status")
]


def _params(
    *,
    prompt: str = "",
    negative: str = "",
    seed: int = -1,
    steps: int = 30,
    octree_resolution: int = 256,
    max_facenum: int = 40000,
    guidance_scale: float = 5.5,
    concept_steps: int = 6,
    model: str = "hunyuan3d-dit-v2-mini-fp16.safetensors",
    checkpoint: str = "DreamShaperXL_Lightning-SFW.safetensors",
    attention_mode: str = "sdpa",
    smooth_normals: bool = False,
    output_format: str = "glb",
    filename_prefix: str | None = None,
) -> GenerationParams:
    fmt = (output_format or "glb").lower().lstrip(".")
    if fmt not in MESH_FORMATS:
        raise ComfyError(f"unsupported format {output_format!r}; use {', '.join(MESH_FORMATS)}")
    return GenerationParams(
        prompt=prompt,
        negative=negative,
        seed=seed,
        steps=steps,
        octree_resolution=octree_resolution,
        max_facenum=max_facenum,
        guidance_scale=guidance_scale,
        concept_steps=concept_steps,
        model=model,
        checkpoint=checkpoint,
        attention_mode=attention_mode,
        smooth_normals=smooth_normals,
        output_format=fmt,
        filename_prefix=filename_prefix
        or (f"3D/hy3d_{slugify(prompt)}" if prompt else "3D/hy3d_image"),
    )


async def _wait_async(
    client: Hy3DClient,
    job_id: str,
    timeout: int,
    destination: str | None,
    ctx: Context,
) -> dict:
    """Block on the job while forwarding live progress to the MCP client."""
    task = asyncio.create_task(
        asyncio.to_thread(client.wait, job_id, timeout, 2.0, destination)
    )
    last_percent: float | None = None
    while not task.done():
        await asyncio.sleep(1.0)
        progress = client.progress(job_id)
        if not progress or progress.get("percent") is None:
            continue
        if progress["percent"] == last_percent:
            continue
        last_percent = progress["percent"]
        detail = progress.get("stage") or "working"
        if progress.get("steps"):
            detail += f" {progress.get('step')}/{progress['steps']}"
        await ctx.report_progress(progress["percent"], 100, detail)
    return await task


async def _run(
    params: GenerationParams,
    *,
    prompt: str | None = None,
    image: str | None = None,
    destination: str | None = None,
    timeout: int = 1200,
    ctx: Context,
    free_after: bool = False,
) -> dict:
    with Hy3DClient() as client:
        if image:
            job = client.start_image_to_3d(params, image, destination)
        else:
            job = client.start_text_to_3d(params, destination)
        status = await _wait_async(client, job["job_id"], timeout, destination, ctx)
        status.setdefault("params", job.get("params"))
        if free_after and status.get("state") == "completed":
            try:
                status["memory"] = client.free_memory()
            except ComfyError as exc:
                status["memory_error"] = str(exc)
        return status


# --------------------------------------------------------------------------- #
# diagnostics
# --------------------------------------------------------------------------- #

@mcp.tool()
def server_status() -> dict:
    """Check ComfyUI: version, device, queue, installed Hy3D nodes, models, output dir.

    Call this first when something fails — it separates "ComfyUI is down" from
    "workflow/model is missing".
    """
    try:
        with Hy3DClient() as client:
            return client.server_status()
    except ComfyError as exc:
        return {
            "comfyui_url": os.environ.get("HY3D_COMFYUI_URL", "http://127.0.0.1:8188"),
            "ok": False,
            "error": str(exc),
            "hint": "start ComfyUI (main.py) or set HY3D_COMFYUI_URL",
        }


@mcp.tool()
def free_memory(
    unload_models: Annotated[
        bool, Field(description="Drop cached checkpoints and diffusion models")
    ] = True,
    release_ram: Annotated[
        bool, Field(description="Return freed allocations to the OS (torch cache)")
    ] = True,
) -> dict:
    """Free ComfyUI memory without restarting it.

    Unloads cached models (~4-6 GB on this pipeline) and releases RAM. The next
    generation becomes a cold start: models are read from disk again. Useful
    after a batch of assets or when the Mac is under memory pressure.
    """
    try:
        with Hy3DClient() as client:
            return {"ok": True, **client.free_memory(unload_models, release_ram)}
    except ComfyError as exc:
        return {"ok": False, "error": str(exc)}


# --------------------------------------------------------------------------- #
# text -> 3D
# --------------------------------------------------------------------------- #

@mcp.tool()
def start_text_to_3d(
    prompt: Annotated[str, Field(description="Object description, RU or EN")],
    negative: Annotated[str, Field(description="What to avoid; empty = built-in default")] = "",
    seed: Seed = -1,
    steps: Steps = 30,
    octree_resolution: Octree = 256,
    max_facenum: MaxFaces = 40000,
    guidance_scale: Guidance = 5.5,
    model: Annotated[
        str, Field(description="Mesh model from ComfyUI/models/diffusion_models")
    ] = "hunyuan3d-dit-v2-mini-fp16.safetensors",
    attention_mode: Annotated[str, Field(description="sdpa (default) or sageattn on CUDA")] = "sdpa",
    output_format: OutputFormat = "glb",
    destination: Destination = None,
) -> dict:
    """Queue text -> concept image -> 3D mesh. Returns immediately with a job id."""
    params = _params(
        prompt=prompt,
        negative=negative,
        seed=seed,
        steps=steps,
        octree_resolution=octree_resolution,
        max_facenum=max_facenum,
        guidance_scale=guidance_scale,
        model=model,
        attention_mode=attention_mode,
        output_format=output_format,
    )
    with Hy3DClient() as client:
        return client.start_text_to_3d(params, destination)


@mcp.tool()
async def generate_3d(
    ctx: Context,
    prompt: Annotated[str, Field(description="Object description, RU or EN")],
    negative: Annotated[str, Field(description="What to avoid; empty = built-in default")] = "",
    seed: Seed = -1,
    steps: Steps = 30,
    octree_resolution: Octree = 256,
    max_facenum: MaxFaces = 40000,
    guidance_scale: Guidance = 5.5,
    model: Annotated[
        str, Field(description="Mesh model from ComfyUI/models/diffusion_models")
    ] = "hunyuan3d-dit-v2-mini-fp16.safetensors",
    attention_mode: Annotated[str, Field(description="sdpa (default) or sageattn on CUDA")] = "sdpa",
    output_format: OutputFormat = "glb",
    destination: Destination = None,
    timeout_seconds: Timeout = 1200,
    free_after: Annotated[
        bool,
        Field(
            description=(
                "Unload models from ComfyUI memory right after a successful run "
                "(frees RAM, next generation is cold)"
            )
        ),
    ] = False,
) -> dict:
    """Text -> 3D mesh, blocking until the GLB is ready (typically 3-6 min).

    Use `destination` to drop the file into the calling project, e.g.
    ``/path/to/game/assets/models/chest.glb``. Pass a bigger ``timeout_seconds``
    for HQ settings; on timeout the returned job id can be polled with
    ``wait_for_job``. Live progress (stage, step/total, estimated percent) is
    sent as MCP progress notifications while the call is running.
    """
    params = _params(
        prompt=prompt,
        negative=negative,
        seed=seed,
        steps=steps,
        octree_resolution=octree_resolution,
        max_facenum=max_facenum,
        guidance_scale=guidance_scale,
        model=model,
        attention_mode=attention_mode,
        output_format=output_format,
    )
    return await _run(
        params,
        prompt=prompt,
        destination=destination,
        timeout=timeout_seconds,
        ctx=ctx,
        free_after=free_after,
    )


# --------------------------------------------------------------------------- #
# image -> 3D
# --------------------------------------------------------------------------- #

@mcp.tool()
def start_image_to_3d(
    image: Annotated[
        str, Field(description="Local image path or http(s) URL (png/jpg/webp/bmp)")
    ],
    seed: Seed = -1,
    steps: Steps = 30,
    octree_resolution: Octree = 256,
    max_facenum: MaxFaces = 40000,
    guidance_scale: Guidance = 5.5,
    model: Annotated[
        str, Field(description="Mesh model from ComfyUI/models/diffusion_models")
    ] = "hunyuan3d-dit-v2-mini-fp16.safetensors",
    attention_mode: Annotated[str, Field(description="sdpa (default) or sageattn on CUDA")] = "sdpa",
    output_format: OutputFormat = "glb",
    destination: Destination = None,
) -> dict:
    """Queue your own picture -> 3D mesh (SDXL branch skipped). Returns a job id.

    The background is removed automatically, so a plain reference/photo works.
    """
    params = _params(
        seed=seed,
        steps=steps,
        octree_resolution=octree_resolution,
        max_facenum=max_facenum,
        guidance_scale=guidance_scale,
        model=model,
        attention_mode=attention_mode,
        output_format=output_format,
    )
    with Hy3DClient() as client:
        return client.start_image_to_3d(params, image, destination)


@mcp.tool()
async def generate_3d_from_image(
    ctx: Context,
    image: Annotated[
        str, Field(description="Local image path or http(s) URL (png/jpg/webp/bmp)")
    ],
    seed: Seed = -1,
    steps: Steps = 30,
    octree_resolution: Octree = 256,
    max_facenum: MaxFaces = 40000,
    guidance_scale: Guidance = 5.5,
    model: Annotated[
        str, Field(description="Mesh model from ComfyUI/models/diffusion_models")
    ] = "hunyuan3d-dit-v2-mini-fp16.safetensors",
    attention_mode: Annotated[str, Field(description="sdpa (default) or sageattn on CUDA")] = "sdpa",
    output_format: OutputFormat = "glb",
    destination: Destination = None,
    timeout_seconds: Timeout = 900,
    free_after: Annotated[
        bool,
        Field(
            description=(
                "Unload models from ComfyUI memory right after a successful run "
                "(frees RAM, next generation is cold)"
            )
        ),
    ] = False,
) -> dict:
    """Image -> 3D mesh, blocking until the GLB is ready (typically 2-4 min).

    Faster than the text path because no concept image is generated. Use
    `destination` to copy the asset into the calling project. Live progress is
    sent as MCP progress notifications while the call is running.
    """
    params = _params(
        seed=seed,
        steps=steps,
        octree_resolution=octree_resolution,
        max_facenum=max_facenum,
        guidance_scale=guidance_scale,
        model=model,
        attention_mode=attention_mode,
        output_format=output_format,
    )
    return await _run(
        params,
        image=image,
        destination=destination,
        timeout=timeout_seconds,
        ctx=ctx,
        free_after=free_after,
    )


# --------------------------------------------------------------------------- #
# job control
# --------------------------------------------------------------------------- #

@mcp.tool()
def job_status(
    job_id: Annotated[str, Field(description="Job id returned by start_* / generate_*")],
    destination: Annotated[
        str | None, Field(description="If set, copy a finished result here too")
    ] = None,
) -> dict:
    """State of one job: queued/running/completed/failed, elapsed, result path.

    While running, `progress` holds the current stage, `step/steps` of that node
    and an estimated overall percent.
    """
    with Hy3DClient() as client:
        return client.status(job_id, destination)


@mcp.tool()
async def wait_for_job(
    ctx: Context,
    job_id: Annotated[str, Field(description="Job id returned by start_*")],
    timeout_seconds: Timeout = 900,
    destination: Annotated[
        str | None, Field(description="If set, copy the result here once finished")
    ] = None,
) -> dict:
    """Poll a job until it finishes or the timeout expires (safe to call again).

    Emits MCP progress notifications (stage, step/total, estimated percent) and
    returns the same payload as job_status. Progress is only available while the
    process that submitted the job is running, because ComfyUI routes execution
    events to the submitting client.
    """
    with Hy3DClient() as client:
        return await _wait_async(client, job_id, timeout_seconds, destination, ctx)


@mcp.tool()
def cancel_job(
    job_id: Annotated[str, Field(description="Job id to cancel or dequeue")],
) -> dict:
    """Cancel a running job (interrupt) or remove a queued one."""
    with Hy3DClient() as client:
        return client.cancel(job_id)


@mcp.tool()
def copy_result(
    job_id: Annotated[str, Field(description="Finished job id")],
    destination: Annotated[
        str, Field(description="Directory or file path to copy the mesh to")
    ],
) -> dict:
    """Copy a finished job's mesh out of ComfyUI into another project."""
    with Hy3DClient() as client:
        status = client.status(job_id)
        result = status.get("result") or {}
        if status.get("state") != "completed" or not result.get("comfy_filename"):
            return {
                "job_id": job_id,
                "state": status.get("state"),
                "error": "job has no finished mesh yet",
                "status": status,
            }
        copied = client.copy_result(result["comfy_filename"], destination)
        return {
            "job_id": job_id,
            "source": result.get("path"),
            "destination": copied,
            "size_bytes": result.get("size_bytes"),
        }


@mcp.tool()
def list_outputs(
    limit: Annotated[int, Field(description="How many recent meshes to list")] = 20,
) -> dict:
    """Recent meshes in ComfyUI's output/3D, newest first."""
    with Hy3DClient() as client:
        return {
            "output_dir": str(client.output_dir() / "3D"),
            "files": client.list_outputs(limit),
        }


def main() -> None:
    try:
        mcp.run()
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()