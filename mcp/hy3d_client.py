"""Core client for the local Hy3D pipeline (Hunyuan3D-2 mini inside ComfyUI).

Everything here talks HTTP to a running ComfyUI; nothing loads torch or models
in-process. Both the MCP server (``server.py``) and the CLI (``cli.py``) are thin
shells over :class:`Hy3DClient`.

Pipeline (text mode):
    prompt -> Hy3DPromptTranslate (RU->EN) -> SDXL concept image
           -> Hy3DPrepareImage (rembg + 518px) -> Hunyuan3D-2 mini mesh
           -> cleanup/decimate -> GLB in ComfyUI ``output/3D``.

Image mode skips the SDXL branch: the uploaded picture goes straight into
``Hy3DPrepareImage.override_image`` (a tiny ``EmptyImage`` satisfies the required
``image`` input, so no node changes and no ComfyUI restart are needed).
"""

from __future__ import annotations

import json
import mimetypes
import os
import random
import re
import shutil
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

__version__ = "0.2.0"

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
API_WORKFLOW = REPO_ROOT / "workflows" / "Hy3D_Unified_api.json"
STATE_FILE = HERE / "state" / "jobs.json"

DEFAULT_URL = os.environ.get("HY3D_COMFYUI_URL", "http://127.0.0.1:8188")
HTTP_TIMEOUT = float(os.environ.get("HY3D_HTTP_TIMEOUT", "30"))

MESH_FORMATS = ("glb", "gltf", "obj", "stl", "ply", "3mf")

DEFAULT_NEGATIVE = (
    "несколько объектов, человек, манекен, беспорядочный фон, текст, "
    "водяной знак, размыто, обрезано"
)

MAX_SEED = 0xFFFFFFFFFFFFFFFF

# ComfyUI sends progress/executing events only to the client that submitted the
# prompt, so this id doubles as the prompt's client_id and the websocket sid.
CLIENT_ID = os.environ.get("HY3D_CLIENT_ID") or f"hy3d-mcp-{os.getpid()}"

# Rough share of wall-clock time per node class, used for an *estimated* percent.
# The precise signal is `step/steps` of the node that is running right now.
STAGE_WEIGHTS = {
    "KSampler": 52,
    "Hy3DPrepareImage": 3,
    "Hy3DGenerateMesh": 35,
    "Hy3DVAEDecode": 7,
    "Hy3DPostprocessMesh": 2,
    "Hy3DExportMesh": 1,
}


class ComfyError(RuntimeError):
    """A ComfyUI-side or connection error, with a message safe to show to a user."""


@dataclass
class GenerationParams:
    """Everything that shapes one generation run."""

    prompt: str = ""
    negative: str = ""
    seed: int = -1
    steps: int = 30
    octree_resolution: int = 256
    max_facenum: int = 40000
    guidance_scale: float = 5.5
    concept_steps: int = 6
    model: str = "hunyuan3d-dit-v2-mini-fp16.safetensors"
    checkpoint: str = "DreamShaperXL_Lightning-SFW.safetensors"
    attention_mode: str = "sdpa"
    smooth_normals: bool = False
    output_format: str = "glb"
    filename_prefix: str | None = None
    destination: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    _resolved_seed: int | None = field(default=None, repr=False)

    def resolved_seed(self) -> int:
        """Pick a seed once per run; -1 means random."""
        if self._resolved_seed is None:
            if self.seed is None or self.seed < 0:
                self._resolved_seed = random.randint(0, MAX_SEED)
            else:
                self._resolved_seed = min(int(self.seed), MAX_SEED)
        return self._resolved_seed


# --------------------------------------------------------------------------- #
# workflow graphs
# --------------------------------------------------------------------------- #

def _base_graph() -> dict[str, Any]:
    if not API_WORKFLOW.exists():
        raise ComfyError(f"workflow not found: {API_WORKFLOW}")
    return json.loads(API_WORKFLOW.read_text(encoding="utf-8"))


def _safe_prefix(params: GenerationParams) -> str:
    if params.filename_prefix:
        return params.filename_prefix.strip("/")
    return f"3D/hy3d_{time.strftime('%Y%m%d_%H%M%S')}"


def _apply_params(graph: dict[str, Any], params: GenerationParams, seed: int) -> None:
    prefix = _safe_prefix(params)
    graph["9"]["inputs"].update(
        model=params.model, attention_mode=params.attention_mode
    )
    graph["10"]["inputs"].update(
        seed=seed,
        steps=int(params.steps),
        guidance_scale=float(params.guidance_scale),
    )
    graph["11"]["inputs"]["octree_resolution"] = int(params.octree_resolution)
    graph["12"]["inputs"].update(
        max_facenum=int(params.max_facenum),
        smooth_normals=bool(params.smooth_normals),
    )
    graph["13"]["inputs"].update(
        filename_prefix=prefix, file_format=params.output_format
    )
    graph["15"]["inputs"]["filename_prefix"] = f"hy3d_ref/{prefix.split('/')[-1]}"
    if "1" in graph:
        graph["1"]["inputs"]["ckpt_name"] = params.checkpoint
    if "4" in graph:
        graph["4"]["inputs"].update(width=1024, height=1024, batch_size=1)
    if "5" in graph:
        graph["5"]["inputs"].update(
            seed=seed, steps=int(params.concept_steps), cfg=1.5
        )


def build_text_graph(params: GenerationParams) -> dict[str, Any]:
    """Prompt -> concept image -> mesh."""
    graph = _base_graph()
    seed = params.resolved_seed()
    graph["16"]["inputs"]["text"] = params.prompt
    graph["17"]["inputs"]["text"] = params.negative or DEFAULT_NEGATIVE
    graph["5"]["inputs"]["seed"] = seed
    _apply_params(graph, params, seed)
    return graph


def build_image_graph(params: GenerationParams, image_name: str) -> dict[str, Any]:
    """User picture -> mesh (SDXL branch removed entirely)."""
    graph = _base_graph()
    seed = params.resolved_seed()
    for node_id in ("1", "2", "3", "4", "5", "6", "16", "17"):
        graph.pop(node_id, None)

    # Hy3DPrepareImage requires `image`; a tiny EmptyImage satisfies it while
    # `override_image` carries the real picture.
    graph["7"] = {
        "class_type": "EmptyImage",
        "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": 0},
    }
    graph["18"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
    graph["8"]["inputs"]["image"] = ["7", 0]
    graph["8"]["inputs"]["override_image"] = ["18", 0]
    _apply_params(graph, params, seed)
    return graph


# --------------------------------------------------------------------------- #
# progress
# --------------------------------------------------------------------------- #

class ProgressTracker:
    """Background websocket reader for ComfyUI ``executing``/``progress`` events.

    ComfyUI only pushes progress to the sid that submitted the prompt, so the
    tracker connects with :data:`CLIENT_ID` — the same id used in ``/prompt``.
    Everything is optional: without a live socket the client still reports
    queue state and elapsed time.
    """

    def __init__(self, ws_url: str) -> None:
        self._url = ws_url
        self._lock = threading.Lock()
        self._events: dict[str, dict[str, Any]] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="hy3d-progress", daemon=True)
        self._thread.start()

    # -- public API --------------------------------------------------------- #

    def snapshot(self, prompt_id: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._events.get(prompt_id)
            if not entry:
                return None
            return {**entry, "done": list(entry.get("done") or ())}

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)

    # -- websocket loop ----------------------------------------------------- #

    def _run(self) -> None:
        try:
            from websockets.sync.client import connect
        except ImportError:  # progress is optional
            return

        delay = 0.5
        while not self._stop.is_set():
            try:
                with connect(self._url, open_timeout=5, max_size=None) as ws:
                    delay = 0.5
                    while not self._stop.is_set():
                        try:
                            raw = ws.recv(timeout=1.0)
                        except TimeoutError:
                            continue
                        if isinstance(raw, bytes):
                            continue  # preview frames
                        try:
                            event = json.loads(raw)
                        except (TypeError, ValueError):
                            continue
                        self._apply(event)
            except Exception:  # ComfyUI restart, refused connection, ...
                if self._stop.is_set():
                    break
                time.sleep(delay)
                delay = min(delay * 2, 5.0)

    def _apply(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        data = event.get("data") or {}
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            return
        node = data.get("node")
        node_id = str(node) if node not in (None, "") else None

        with self._lock:
            entry = self._events.setdefault(
                prompt_id, {"done": [], "node": None, "step": None, "steps": None}
            )

            if kind == "execution_cached":
                for cached in data.get("nodes") or ():
                    cached_id = str(cached)
                    if cached_id not in entry["done"]:
                        entry["done"].append(cached_id)
                entry["updated_at"] = time.time()
                return

            if kind == "progress":
                if node_id and entry["node"] and node_id != entry["node"]:
                    entry["done"].append(entry["node"])
                if node_id:
                    entry["node"] = node_id
                entry["step"] = data.get("value")
                entry["steps"] = data.get("max")
                entry["updated_at"] = time.time()
                return

            if kind == "executing":
                if node_id:
                    if entry["node"] and node_id != entry["node"]:
                        entry["done"].append(entry["node"])
                    entry["node"] = node_id
                    entry["step"] = None
                    entry["steps"] = None
                    entry["updated_at"] = time.time()
                elif entry["node"]:
                    if entry["node"] not in entry["done"]:
                        entry["done"].append(entry["node"])
                    entry["updated_at"] = time.time()
                return

            if kind in ("execution_success", "execution_error"):
                entry["finished"] = True
                entry["updated_at"] = time.time()

            if len(self._events) > 100:
                oldest = sorted(
                    self._events, key=lambda k: self._events[k].get("updated_at", 0)
                )[:-100]
                for key in oldest:
                    self._events.pop(key, None)


# --------------------------------------------------------------------------- #
# client
# --------------------------------------------------------------------------- #

class Hy3DClient:
    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = (base_url or DEFAULT_URL).rstrip("/")
        self._http = httpx.Client(timeout=HTTP_TIMEOUT)
        self._output_dir: Path | None = None
        self._object_info: dict[str, Any] | None = None
        self._tracker: ProgressTracker | None = None

    # -- plumbing ----------------------------------------------------------- #

    def close(self) -> None:
        if self._tracker is not None:
            self._tracker.stop()
            self._tracker = None
        self._http.close()

    def __enter__(self) -> "Hy3DClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _get(self, path: str, **kw: Any) -> Any:
        try:
            r = self._http.get(f"{self.base_url}{path}", **kw)
        except httpx.HTTPError as exc:
            raise ComfyError(
                f"ComfyUI is not reachable at {self.base_url} ({exc.__class__.__name__}). "
                "Start it and try again."
            ) from exc
        if r.status_code != 200:
            raise ComfyError(f"GET {path} -> HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    def _post(self, path: str, **kw: Any) -> httpx.Response:
        try:
            return self._http.post(f"{self.base_url}{path}", **kw)
        except httpx.HTTPError as exc:
            raise ComfyError(
                f"ComfyUI is not reachable at {self.base_url} ({exc.__class__.__name__})."
            ) from exc

    def system_stats(self) -> dict[str, Any]:
        return self._get("/system_stats")

    @staticmethod
    def _memory_block(stats: dict[str, Any]) -> dict[str, Any]:
        system = stats.get("system", {})
        device = (stats.get("devices") or [{}])[0]

        def gb(value: Any) -> float | None:
            return round(value / 1e9, 2) if isinstance(value, (int, float)) else None

        return {
            "ram_total_gb": gb(system.get("ram_total")),
            "ram_free_gb": gb(system.get("ram_free")),
            "vram_total_gb": gb(device.get("vram_total")),
            "vram_free_gb": gb(device.get("vram_free")),
        }

    def memory(self) -> dict[str, Any]:
        return self._memory_block(self.system_stats())

    def free_memory(
        self, unload_models: bool = True, release_ram: bool = True
    ) -> dict[str, Any]:
        """Ask ComfyUI to drop cached models and release memory (no restart)."""
        before = self.memory()
        response = self._post(
            "/free",
            json={"unload_models": bool(unload_models), "free_memory": bool(release_ram)},
        )
        if response.status_code != 200:
            raise ComfyError(
                f"ComfyUI refused /free (HTTP {response.status_code}): {response.text[:300]}"
            )
        time.sleep(1.0)
        after = self.memory()
        freed = None
        if before.get("ram_free_gb") is not None and after.get("ram_free_gb") is not None:
            freed = round(after["ram_free_gb"] - before["ram_free_gb"], 2)
        return {
            "unload_models": bool(unload_models),
            "release_ram": bool(release_ram),
            "freed_ram_gb": freed,
            "before": before,
            "after": after,
            "note": "models are reloaded on the next generation (cold start)",
        }

    def object_info(self) -> dict[str, Any]:
        if self._object_info is None:
            self._object_info = self._get("/object_info")
        return self._object_info

    def queue(self) -> dict[str, Any]:
        return self._get("/queue")

    def history(self, prompt_id: str | None = None) -> dict[str, Any]:
        path = f"/history/{prompt_id}" if prompt_id else "/history"
        return self._get(path)

    # -- live progress ------------------------------------------------------- #

    def _ws_url(self) -> str:
        scheme = "wss" if self.base_url.startswith("https") else "ws"
        host = self.base_url.split("://", 1)[-1]
        return f"{scheme}://{host}/ws?clientId={urllib.parse.quote(CLIENT_ID)}"

    def _ensure_tracker(self) -> ProgressTracker:
        if self._tracker is None:
            self._tracker = ProgressTracker(self._ws_url())
        return self._tracker

    def progress(self, job_id: str) -> dict[str, Any] | None:
        """Live stage of a running job: node, step/steps, estimated overall percent."""
        snapshot = self._ensure_tracker().snapshot(job_id)
        if not snapshot:
            return None

        record = self._state().get(job_id, {})
        node_types = {str(k): v for k, v in (record.get("nodes") or {}).items()}
        node = str(snapshot["node"]) if snapshot.get("node") else None
        step, steps = snapshot.get("step"), snapshot.get("steps")
        fraction = (step / steps) if step is not None and steps else None

        weights = {
            node_id: STAGE_WEIGHTS.get(node_type, 0)
            for node_id, node_type in node_types.items()
        }
        total_weight = sum(weights.values())
        done = {str(x) for x in snapshot.get("done") or ()}
        reached = sum(weights.get(node_id, 0) for node_id in done)
        if node and fraction is not None:
            reached += weights.get(node, 0) * fraction

        percent = (
            round(100 * reached / total_weight, 1) if total_weight and (node or done) else None
        )
        return {
            "stage": node_types.get(node or "", node),
            "node": node,
            "step": step,
            "steps": steps,
            "percent": percent,
            "estimated": True,
            "updated_at": snapshot.get("updated_at"),
        }

    # -- output locations --------------------------------------------------- #

    def output_dir(self) -> Path:
        if self._output_dir is not None:
            return self._output_dir
        override = os.environ.get("HY3D_COMFY_OUTPUT_DIR")
        if override:
            self._output_dir = Path(override).expanduser()
            return self._output_dir
        try:
            argv = self.system_stats().get("system", {}).get("argv") or []
            base = Path(argv[0]).resolve().parent if argv else Path.home() / "ComfyUI"
        except ComfyError:
            base = Path.home() / "ComfyUI"
        self._output_dir = base / "output"
        return self._output_dir

    def comfy_file(self, relative: str) -> Path:
        return self.output_dir() / relative.lstrip("/")

    def file_url(self, relative: str) -> str:
        sub, name = os.path.split(relative.lstrip("/"))
        query = urllib.parse.urlencode(
            {"filename": name, "subfolder": sub, "type": "output"}
        )
        return f"{self.base_url}/view?{query}"

    # -- submit / upload ---------------------------------------------------- #

    def submit(self, graph: dict[str, Any]) -> str:
        payload = {"prompt": graph, "client_id": CLIENT_ID}
        r = self._post("/prompt", json=payload)
        if r.status_code != 200:
            raise ComfyError(_format_prompt_error(r))
        data = r.json()
        if data.get("node_errors") or not data.get("prompt_id"):
            raise ComfyError(_format_prompt_error(r))
        return data["prompt_id"]

    def upload_image(self, image: str | os.PathLike[str]) -> str:
        """Upload a local file or URL into ComfyUI ``input/hy3d``; return its ref."""
        target = str(image)
        if target.startswith(("http://", "https://")):
            try:
                resp = httpx.get(target, follow_redirects=True, timeout=120)
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                raise ComfyError(f"cannot download image {target}: {exc}") from exc
            name = Path(urllib.parse.urlparse(target).path).name or "reference.png"
            payload = resp.content
        else:
            path = Path(target).expanduser()
            if not path.is_file():
                raise ComfyError(f"image not found: {path}")
            name, payload = path.name, path.read_bytes()

        suffix = Path(name).suffix.lower()
        if suffix not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            raise ComfyError(
                f"unsupported image type {suffix!r}; use png/jpg/webp/bmp"
            )
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        r = self._post(
            "/upload/image",
            files={"image": (name, payload, mime)},
            data={"subfolder": "hy3d", "type": "input", "overwrite": "true"},
        )
        if r.status_code != 200:
            raise ComfyError(f"upload failed (HTTP {r.status_code}): {r.text[:300]}")
        info = r.json()
        sub = (info.get("subfolder") or "").strip("/")
        final = info.get("name") or name
        return f"{sub}/{final}" if sub else final

    # -- state (start times, requested destination) ------------------------- #

    @staticmethod
    def _state() -> dict[str, Any]:
        if not STATE_FILE.exists():
            return {}
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    @staticmethod
    def _remember(prompt_id: str, record: dict[str, Any]) -> None:
        state = Hy3DClient._state()
        state[prompt_id] = record
        if len(state) > 200:
            for key in sorted(state, key=lambda k: state[k].get("submitted_at", 0))[:-200]:
                state.pop(key, None)
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(STATE_FILE)

    # -- generation --------------------------------------------------------- #

    def start_text_to_3d(
        self, params: GenerationParams, destination: str | None = None
    ) -> dict[str, Any]:
        if not params.prompt or not params.prompt.strip():
            raise ComfyError("prompt is empty")
        graph = build_text_graph(params)
        prompt_id = self.submit(graph)
        return self._record_submit(prompt_id, "text", params, destination, graph=graph)

    def start_image_to_3d(
        self,
        params: GenerationParams,
        image: str | os.PathLike[str],
        destination: str | None = None,
    ) -> dict[str, Any]:
        image_ref = self.upload_image(image)
        graph = build_image_graph(params, image_ref)
        prompt_id = self.submit(graph)
        return self._record_submit(
            prompt_id,
            "image",
            params,
            destination,
            {"source_image": image_ref},
            graph=graph,
        )

    def _record_submit(
        self,
        prompt_id: str,
        kind: str,
        params: GenerationParams,
        destination: str | None,
        extra: dict[str, Any] | None = None,
        graph: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        record = {
            "job_id": prompt_id,
            "kind": kind,
            "state": "submitted",
            "submitted_at": time.time(),
            "params": {
                "prompt": params.prompt,
                "seed": params.resolved_seed(),
                "random_seed": params.seed is None or params.seed < 0,
                "steps": params.steps,
                "octree_resolution": params.octree_resolution,
                "max_facenum": params.max_facenum,
                "output_format": params.output_format,
            },
            "destination": destination,
            "nodes": {
                str(node_id): node.get("class_type", "")
                for node_id, node in (graph or {}).items()
            },
            **(extra or {}),
        }
        self._remember(prompt_id, record)
        return record

    # -- job introspection -------------------------------------------------- #

    def status(self, job_id: str, destination: str | None = None) -> dict[str, Any]:
        record = self._state().get(job_id, {})
        dest = destination or record.get("destination")

        entry = self.history(job_id).get(job_id)
        if entry:
            return self._status_from_history(job_id, entry, record, dest)

        queue = self.queue()
        running = [item[1] for item in queue.get("queue_running", [])]
        pending = [item[1] for item in queue.get("queue_pending", [])]
        now = time.time()
        started = record.get("submitted_at")

        result: dict[str, Any] = {
            "job_id": job_id,
            "kind": record.get("kind"),
            "state": "unknown",
            "params": record.get("params"),
        }
        if started:
            result["elapsed_seconds"] = round(now - started, 1)
        if job_id in running:
            result["state"] = "running"
            progress = self.progress(job_id)
            if progress:
                result["progress"] = progress
        elif job_id in pending:
            result["state"] = "queued"
            result["queue_position"] = pending.index(job_id) + 1
            result["busy"] = len(running) > 0
        elif record:
            result["state"] = "unknown"
            result["hint"] = (
                "job is not queued and has no history entry; ComfyUI may have been "
                "restarted or the job cancelled"
            )
        else:
            result["hint"] = "unknown job id"
        return result

    def _status_from_history(
        self,
        job_id: str,
        entry: dict[str, Any],
        record: dict[str, Any],
        dest: str | None,
    ) -> dict[str, Any]:
        status = entry.get("status") or {}
        messages = status.get("messages") or []
        completed = bool(status.get("completed"))
        failed_msg = next((m for m in messages if m and m[0] == "execution_error"), None)
        started = record.get("submitted_at")
        end_stamp = next(
            (m[1].get("timestamp") for m in messages if m and m[0] == "execution_success"),
            None,
        )

        result: dict[str, Any] = {
            "job_id": job_id,
            "kind": record.get("kind"),
            "params": record.get("params"),
        }
        if started:
            elapsed = (end_stamp / 1000 - started) if end_stamp else None
            if elapsed is not None and elapsed > 0:
                result["elapsed_seconds"] = round(elapsed, 1)

        if failed_msg or status.get("status_str") == "error":
            detail = failed_msg[1] if failed_msg else {}
            result.update(
                state="failed",
                error=detail.get("exception_message") or "ComfyUI reported an error",
                node=detail.get("node_type") or detail.get("node_id"),
            )
            return result

        mesh, preview = _extract_outputs(entry)
        if not completed or not mesh:
            result.update(
                state="failed" if completed else "unknown",
                error="job finished without a mesh output",
            )
            return result

        result["state"] = "completed"
        result["result"] = self._describe_mesh(mesh, preview)
        if dest:
            try:
                result["result"]["copied_to"] = self.copy_result(mesh, dest)
            except (OSError, ComfyError) as exc:
                result["result"]["copy_error"] = str(exc)
        return result

    def _describe_mesh(self, relative: str, preview: str | None) -> dict[str, Any]:
        path = self.comfy_file(relative)
        info: dict[str, Any] = {
            "path": str(path),
            "comfy_filename": relative,
            "url": self.file_url(relative),
            "format": path.suffix.lstrip(".").lower(),
        }
        if path.exists():
            info["size_bytes"] = path.stat().st_size
        else:
            info["missing_on_disk"] = True
        if preview:
            info["preview_path"] = str(self.comfy_file(preview))
            info["preview_url"] = self.file_url(preview)
        return info

    def wait(
        self,
        job_id: str,
        timeout: float = 900,
        poll: float = 2.0,
        destination: str | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        deadline = time.time() + timeout
        while True:
            status = self.status(job_id, destination)
            if on_progress is not None and status.get("progress"):
                try:
                    on_progress(status["progress"])
                except Exception:  # a broken callback must not kill the job
                    pass
            if status["state"] in ("completed", "failed", "cancelled"):
                return status
            if time.time() >= deadline:
                status["timed_out"] = True
                status["hint"] = (
                    f"still {status['state']} after {int(timeout)}s; the job keeps "
                    "running in ComfyUI — call job_status or wait_for_job again"
                )
                return status
            time.sleep(poll)

    def cancel(self, job_id: str) -> dict[str, Any]:
        queue = self.queue()
        running = [item[1] for item in queue.get("queue_running", [])]
        pending = [item[1] for item in queue.get("queue_pending", [])]
        if job_id in running:
            self._post("/interrupt", json={})
            return {"job_id": job_id, "state": "interrupted"}
        if job_id in pending:
            r = self._post("/queue", json={"delete": [job_id]})
            if r.status_code != 200:
                raise ComfyError(f"could not remove job: HTTP {r.status_code}")
            return {"job_id": job_id, "state": "removed_from_queue"}
        return {"job_id": job_id, "state": self.status(job_id)["state"]}

    # -- copying results ----------------------------------------------------- #

    def copy_result(self, relative: str, destination: str) -> str:
        source = self.comfy_file(relative)
        if not source.exists():
            raise ComfyError(f"result file is missing on disk: {source}")
        dest = Path(destination).expanduser()
        looks_like_dir = (
            destination.endswith(os.sep)
            or dest.is_dir()
            or dest.suffix == ""
        )
        if looks_like_dir:
            dest = dest / source.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        return str(dest.resolve())

    # -- discovery ----------------------------------------------------------- #

    def list_outputs(self, limit: int = 20) -> list[dict[str, Any]]:
        root = self.output_dir() / "3D"
        if not root.exists():
            return []
        files = [
            p for p in root.rglob("*")
            if p.is_file() and p.suffix.lstrip(".").lower() in MESH_FORMATS
        ]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        out = []
        for path in files[: max(1, min(limit, 200))]:
            stat = path.stat()
            out.append(
                {
                    "path": str(path),
                    "comfy_filename": str(path.relative_to(self.output_dir())),
                    "size_bytes": stat.st_size,
                    "modified": time.strftime(
                        "%Y-%m-%dT%H:%M:%S", time.localtime(stat.st_mtime)
                    ),
                }
            )
        return out

    def server_status(self) -> dict[str, Any]:
        stats = self.system_stats()
        info = self.object_info()
        queue = self.queue()
        missing = [
            name
            for name in (
                "Hy3DGenerateMesh",
                "Hy3DPrepareImage",
                "Hy3DModelLoader",
                "Hy3DExportMesh",
            )
            if name not in info
        ]
        sysinfo = stats.get("system", {})
        devices = [
            {"name": d.get("name"), "type": d.get("type"), "vram_total": d.get("vram_total")}
            for d in stats.get("devices", [])
        ]
        return {
            "hy3d_local_version": __version__,
            "comfyui_url": self.base_url,
            "comfyui_version": sysinfo.get("comfyui_version"),
            "python": sysinfo.get("python_version", "").split()[0],
            "devices": devices,
            "queue": {
                "running": len(queue.get("queue_running", [])),
                "pending": len(queue.get("queue_pending", [])),
            },
            "memory": self._memory_block(stats),
            "nodes_ok": not missing,
            "missing_nodes": missing,
            "mesh_models": _combo_values(info, "Hy3DModelLoader", "model"),
            "checkpoints": _combo_values(info, "CheckpointLoaderSimple", "ckpt_name"),
            "output_dir": str(self.output_dir()),
            "output_dir_exists": self.output_dir().exists(),
        }


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _extract_outputs(entry: dict[str, Any]) -> tuple[str | None, str | None]:
    mesh: str | None = None
    preview: str | None = None
    for node in (entry.get("outputs") or {}).values():
        result = node.get("result")
        if isinstance(result, list) and result:
            candidate = result[0]
            if isinstance(candidate, str) and candidate.lstrip("/").lower().endswith(
                tuple(f".{fmt}" for fmt in MESH_FORMATS)
            ):
                mesh = candidate.lstrip("/")
        for image in node.get("images") or []:
            name = image.get("filename")
            if not name:
                continue
            sub = (image.get("subfolder") or "").strip("/")
            relative = f"{sub}/{name}" if sub else name
            if relative.startswith("hy3d_ref"):
                preview = relative
    return mesh, preview


def _combo_values(info: dict[str, Any], node: str, name: str) -> list[str]:
    try:
        spec = info[node]["input"]["required"][name][0]
    except (KeyError, IndexError, TypeError):
        return []
    return list(spec) if isinstance(spec, list) else []


def _format_prompt_error(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return f"ComfyUI rejected the workflow (HTTP {response.status_code}): {response.text[:400]}"

    parts: list[str] = []
    error = data.get("error")
    if isinstance(error, dict):
        parts.append(error.get("message") or error.get("type") or json.dumps(error))
    elif error:
        parts.append(str(error))

    for node_id, node_error in (data.get("node_errors") or {}).items():
        node_type = node_error.get("class_type", "?")
        for err in node_error.get("errors", []):
            message = err.get("message") or err.get("type") or "invalid input"
            details = err.get("details") or ""
            parts.append(f"node {node_id} ({node_type}): {message} {details}".strip())

    return "; ".join(parts) or f"HTTP {response.status_code}: {response.text[:400]}"


def slugify(text: str, limit: int = 40) -> str:
    """ASCII slug for filenames; non-Latin prompts fall back to "model"."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower())
    return slug.strip("-_")[:limit] or "model"