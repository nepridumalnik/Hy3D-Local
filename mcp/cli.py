#!/usr/bin/env python3
"""Command-line front-end for the Hy3D pipeline (same core as the MCP server).

Examples:
    python cli.py status
    python cli.py generate "сундук с металлическими уголками" -o ./chest.glb
    python cli.py image ref.png -o ./assets/helmet.glb --octree 384
    python cli.py jobs
    python cli.py wait <job-id>
    python cli.py outputs -n 10

Run it from anywhere; results stay in ComfyUI's output/3D unless -o is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable

from hy3d_client import (
    ComfyError,
    GenerationParams,
    Hy3DClient,
    MESH_FORMATS,
    __version__ as HY3D_VERSION,
)


def _print(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _progress_printer() -> Callable[[dict], None]:
    """Live one-line progress on stderr (kept off stdout so JSON stays parseable)."""
    state = {"last": None}

    def show(progress: dict) -> None:
        percent = progress.get("percent")
        if percent is None:
            return
        stage = progress.get("stage") or "working"
        if progress.get("steps"):
            stage += f" {progress.get('step')}/{progress['steps']}"
        line = f"[{percent:5.1f}%] {stage}"
        if state["last"] != line:
            state["last"] = line
            if sys.stderr.isatty():
                sys.stderr.write("\r" + line.ljust(60))
                sys.stderr.flush()
            else:
                print(line, file=sys.stderr, flush=True)

    return show


def _status_line(status: dict) -> str:
    state = status.get("state", "?")
    extra = ""
    if status.get("elapsed_seconds") is not None:
        extra = f" ({status['elapsed_seconds']}s)"
    if status.get("queue_position"):
        extra = f" (position {status['queue_position']})"
    result = status.get("result") or {}
    path = result.get("copied_to") or result.get("path")
    if path:
        extra += f"\n  -> {path}"
    if status.get("error"):
        extra += f"\n  ! {status['error']}"
    return f"{status.get('job_id', '?')}: {state}{extra}"


def _params(args: argparse.Namespace, prompt: str = "") -> GenerationParams:
    return GenerationParams(
        prompt=prompt,
        negative=getattr(args, "negative", ""),
        seed=args.seed,
        steps=args.steps,
        octree_resolution=args.octree,
        max_facenum=args.faces,
        guidance_scale=args.guidance,
        concept_steps=args.concept_steps,
        model=args.model,
        checkpoint=args.checkpoint,
        attention_mode=args.attention,
        smooth_normals=args.smooth_normals,
        output_format=args.format,
        filename_prefix=args.prefix,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hy3D local pipeline CLI")
    parser.add_argument(
        "--version",
        action="version",
        version=f"hy3d-local {HY3D_VERSION}",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="ComfyUI URL (default: HY3D_COMFYUI_URL or http://127.0.0.1:8188)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="ComfyUI + nodes + models")

    free = sub.add_parser("free", help="unload ComfyUI models and release RAM")
    free.add_argument(
        "--keep-models", action="store_true", help="release RAM but keep models loaded"
    )

    def add_gen_args(p: argparse.ArgumentParser, timeout_default: int) -> None:
        p.add_argument("-o", "--destination", help="output file or directory to copy into")
        p.add_argument("--seed", type=int, default=-1, help="-1 = random")
        p.add_argument("--steps", type=int, default=30, help="mesh diffusion steps")
        p.add_argument("--octree", type=int, default=256, help="256/384/512 detail")
        p.add_argument("--faces", type=int, default=40000, help="face budget")
        p.add_argument("--guidance", type=float, default=5.5)
        p.add_argument("--concept-steps", type=int, default=6, help="SDXL steps (text mode)")
        p.add_argument("--model", default="hunyuan3d-dit-v2-mini-fp16.safetensors")
        p.add_argument("--checkpoint", default="DreamShaperXL_Lightning-SFW.safetensors")
        p.add_argument("--attention", default="sdpa", choices=["sdpa", "sageattn"])
        p.add_argument("--smooth-normals", action="store_true")
        p.add_argument("--format", default="glb", choices=list(MESH_FORMATS))
        p.add_argument("--prefix", default=None, help="ComfyUI filename prefix")
        p.add_argument("--timeout", type=int, default=timeout_default)
        p.add_argument("--no-wait", action="store_true", help="queue and exit")

    gen = sub.add_parser("generate", help="text -> 3D")
    gen.add_argument("prompt")
    gen.add_argument("--negative", default="")
    add_gen_args(gen, 1200)

    img = sub.add_parser("image", help="picture -> 3D")
    img.add_argument("image")
    add_gen_args(img, 900)

    jobs = sub.add_parser("jobs", help="queue + recently finished jobs")
    jobs.add_argument("-n", type=int, default=10)

    st = sub.add_parser("status-job", help="state of one job")
    st.add_argument("job_id")

    wait = sub.add_parser("wait", help="wait for a job to finish")
    wait.add_argument("job_id")
    wait.add_argument("--timeout", type=int, default=900)
    wait.add_argument("-o", "--destination", default=None)

    cancel = sub.add_parser("cancel", help="cancel / dequeue a job")
    cancel.add_argument("job_id")

    out = sub.add_parser("outputs", help="recent meshes in ComfyUI output/3D")
    out.add_argument("-n", "--limit", type=int, default=20)

    args = parser.parse_args(argv)

    try:
        with Hy3DClient(args.url) as client:
            if args.command == "status":
                _print(client.server_status())
                return 0

            if args.command == "free":
                _print(client.free_memory(unload_models=not args.keep_models))
                return 0

            if args.command == "generate":
                params = _params(args, prompt=args.prompt)
                job = client.start_text_to_3d(params, args.destination)
                _print(job)
                if not args.no_wait:
                    status = client.wait(
                        job["job_id"],
                        args.timeout,
                        destination=args.destination,
                        on_progress=_progress_printer(),
                    )
                    if sys.stderr.isatty():
                        sys.stderr.write("\n")
                    print(_status_line(status))
                return 0

            if args.command == "image":
                params = _params(args)
                job = client.start_image_to_3d(params, args.image, args.destination)
                _print(job)
                if not args.no_wait:
                    status = client.wait(
                        job["job_id"],
                        args.timeout,
                        destination=args.destination,
                        on_progress=_progress_printer(),
                    )
                    if sys.stderr.isatty():
                        sys.stderr.write("\n")
                    print(_status_line(status))
                return 0

            if args.command == "jobs":
                queue = client.queue()
                items = []
                for state, key in (("running", "queue_running"), ("pending", "queue_pending")):
                    for item in queue.get(key, []):
                        items.append({"job_id": item[1], "state": state})
                history = client.history()
                recent = sorted(
                    history.items(),
                    key=lambda kv: (kv[1].get("status", {}).get("messages") or [["", {"timestamp": 0}]])[-1][1].get("timestamp", 0),
                    reverse=True,
                )
                for job_id, _record in recent[: args.n]:
                    items.append({"job_id": job_id, "state": client.status(job_id)["state"]})
                _print(items)
                return 0

            if args.command == "status-job":
                _print(client.status(args.job_id))
                return 0

            if args.command == "wait":
                _print(client.wait(args.job_id, args.timeout, destination=args.destination))
                return 0

            if args.command == "cancel":
                _print(client.cancel(args.job_id))
                return 0

            if args.command == "outputs":
                _print(client.list_outputs(args.limit))
                return 0
    except ComfyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())