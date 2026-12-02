"""Unit tests for hy3d_client — pure Python, no ComfyUI, no GPU, no Blender.

Run: pytest tests/test_hy3d_client.py
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import httpx
import pytest

import hy3d_client
from hy3d_client import (
    ComfyError,
    GenerationParams,
    Hy3DClient,
    ProgressTracker,
    _apply_params,
    _combo_values,
    _extract_outputs,
    _format_prompt_error,
    build_image_graph,
    build_text_graph,
    slugify,
)


# --------------------------------------------------------------------------- #
# slugify
# --------------------------------------------------------------------------- #

def test_slugify_latin():
    assert slugify("Wooden Chest with Metal Corners") == "wooden-chest-with-metal-corners"


def test_slugify_cyrillic_falls_back():
    # non-Latin prompts have no ASCII slug -> deterministic fallback
    assert slugify("сундук с уголками") == "model"


def test_slugify_mixed_and_limit():
    assert slugify("chest 123 !!!!!!", limit=8) == "chest-123"[:8]
    assert len(slugify("a" * 100)) <= 40


def test_slugify_only_punctuation():
    assert slugify("///***") == "model"


# --------------------------------------------------------------------------- #
# seeds
# --------------------------------------------------------------------------- #

def test_resolved_seed_fixed():
    params = GenerationParams(prompt="chest", seed=42)
    assert params.resolved_seed() == 42
    assert params.resolved_seed() == 42  # stable across calls


def test_resolved_seed_random_but_stable():
    params = GenerationParams(prompt="chest", seed=-1)
    first = params.resolved_seed()
    assert 0 <= first <= hy3d_client.MAX_SEED
    assert params.resolved_seed() == first


def test_resolved_seed_clamped():
    params = GenerationParams(seed=10**30)
    assert params.resolved_seed() == hy3d_client.MAX_SEED


# --------------------------------------------------------------------------- #
# graph building
# --------------------------------------------------------------------------- #

def test_build_text_graph_wires_params():
    params = GenerationParams(
        prompt="сундук",
        negative="",
        seed=7,
        steps=33,
        octree_resolution=384,
        max_facenum=12000,
        guidance_scale=4.25,
        concept_steps=4,
        smooth_normals=True,
        output_format="obj",
        filename_prefix="3D/test_run",
    )
    graph = build_text_graph(params)

    assert graph["16"]["inputs"]["text"] == "сундук"
    assert graph["17"]["inputs"]["text"] == hy3d_client.DEFAULT_NEGATIVE
    assert graph["5"]["inputs"]["seed"] == 7
    assert graph["5"]["inputs"]["steps"] == 4
    assert graph["10"]["inputs"]["seed"] == 7
    assert graph["10"]["inputs"]["steps"] == 33
    assert graph["10"]["inputs"]["guidance_scale"] == pytest.approx(4.25)
    assert graph["11"]["inputs"]["octree_resolution"] == 384
    assert graph["12"]["inputs"]["max_facenum"] == 12000
    assert graph["12"]["inputs"]["smooth_normals"] is True
    assert graph["13"]["inputs"]["filename_prefix"] == "3D/test_run"
    assert graph["13"]["inputs"]["file_format"] == "obj"
    assert graph["15"]["inputs"]["filename_prefix"] == "hy3d_ref/test_run"
    assert graph["9"]["inputs"]["attention_mode"] == "sdpa"
    assert graph["1"]["inputs"]["ckpt_name"] == params.checkpoint


def test_build_text_graph_json_serializable():
    graph = build_text_graph(GenerationParams(prompt="chest"))
    json.dumps(graph)  # must not raise


def test_build_image_graph_strips_sdxl_branch():
    params = GenerationParams(seed=3)
    graph = build_image_graph(params, "hy3d/ref.png")

    for node_id in ("1", "2", "3", "4", "5", "6", "16", "17"):
        assert node_id not in graph, f"SDXL node {node_id} must be removed"

    assert graph["7"]["class_type"] == "EmptyImage"
    assert graph["18"]["class_type"] == "LoadImage"
    assert graph["18"]["inputs"]["image"] == "hy3d/ref.png"
    assert graph["8"]["inputs"]["image"] == ["7", 0]
    assert graph["8"]["inputs"]["override_image"] == ["18", 0]
    assert graph["10"]["inputs"]["seed"] == 3
    json.dumps(graph)


def test_apply_params_missing_sdxl_nodes_ok():
    # image graphs have no node "1"/"4"/"5": _apply_params must not KeyError
    graph = {"9": {"class_type": "Hy3DModelLoader", "inputs": {}},
             "10": {"class_type": "Hy3DGenerateMesh", "inputs": {}},
             "11": {"class_type": "Hy3DVAEDecode", "inputs": {}},
             "12": {"class_type": "Hy3DPostprocessMesh", "inputs": {}},
             "13": {"class_type": "Hy3DExportMesh", "inputs": {}},
             "15": {"class_type": "SaveImage", "inputs": {"filename_prefix": ""}}}
    _apply_params(graph, GenerationParams(), 1)
    assert graph["10"]["inputs"]["seed"] == 1


def test_safe_prefix_default_layout():
    prefix = hy3d_client._safe_prefix(GenerationParams())
    assert prefix.startswith("3D/hy3d_")


def test_safe_prefix_strips_traversal():
    prefix = hy3d_client._safe_prefix(GenerationParams(filename_prefix="/abs/path/x"))
    assert prefix == "abs/path/x"
    assert not prefix.startswith("/")


# --------------------------------------------------------------------------- #
# ComfyUI error formatting
# --------------------------------------------------------------------------- #

def _response(status_code: int, *, json_body=None, text: str = "") -> httpx.Response:
    if json_body is not None:
        return httpx.Response(status_code, json=json_body)
    return httpx.Response(status_code, text=text)


def test_format_prompt_error_plain_http():
    resp = _response(500, text="boom " + "x" * 500)
    msg = _format_prompt_error(resp)
    assert "HTTP 500" in msg
    assert len(msg) < 500


def test_format_prompt_error_node_errors():
    body = {
        "error": {"type": "invalid_prompt", "message": "bad graph"},
        "node_errors": {
            "10": {
                "class_type": "Hy3DGenerateMesh",
                "errors": [{"message": "model not found", "details": "hy3d-dit"}],
            }
        },
    }
    msg = _format_prompt_error(_response(400, json_body=body))
    assert "bad graph" in msg
    assert "node 10 (Hy3DGenerateMesh)" in msg
    assert "model not found" in msg


def test_format_prompt_error_only_node_errors():
    body = {"node_errors": {"9": {"class_type": "Hy3DModelLoader",
                                  "errors": [{"type": "missing_input"}]}}}
    msg = _format_prompt_error(_response(400, json_body=body))
    assert "missing_input" in msg


# --------------------------------------------------------------------------- #
# history parsing
# --------------------------------------------------------------------------- #

def test_extract_outputs_mesh_and_preview():
    entry = {
        "outputs": {
            "13": {"result": ["3D/hy3d_2026_chest.glb"]},
            "15": {"images": [
                {"filename": "chest_ref.png", "subfolder": "hy3d_ref/2026"},
                {"filename": "other.png", "subfolder": "output"},
            ]},
            "14": {"result": ["preview.html"]},
        }
    }
    mesh, preview = _extract_outputs(entry)
    assert mesh == "3D/hy3d_2026_chest.glb"
    assert preview == "hy3d_ref/2026/chest_ref.png"


def test_extract_outputs_leading_slash_stripped():
    entry = {"outputs": {"13": {"result": ["/3D/x.stl"]}}}
    mesh, preview = _extract_outputs(entry)
    assert mesh == "3D/x.stl"
    assert preview is None


def test_extract_outputs_empty():
    assert _extract_outputs({}) == (None, None)
    assert _extract_outputs({"outputs": {"1": {"images": []}}}) == (None, None)


def test_extract_outputs_ignores_non_mesh_result():
    entry = {"outputs": {"9": {"result": ["some/text.txt"]}}}
    assert _extract_outputs(entry)[0] is None


def test_combo_values():
    info = {"Hy3DModelLoader": {"input": {"required": {"model": [["a.safetensors", "b.safetensors"]]}}}}
    assert _combo_values(info, "Hy3DModelLoader", "model") == ["a.safetensors", "b.safetensors"]
    assert _combo_values(info, "Missing", "model") == []
    assert _combo_values(info, "Hy3DModelLoader", "missing_field") == []


def test_memory_block_units_and_missing():
    stats = {
        "system": {"ram_total": 17_179_869_184, "ram_free": 8_589_934_592},
        "devices": [{"vram_total": 17_179_869_184, "vram_free": 1_000_000_000}],
    }
    block = Hy3DClient._memory_block(stats)
    assert block["ram_total_gb"] == 17.18
    assert block["ram_free_gb"] == 8.59
    assert block["vram_free_gb"] == 1.0
    assert Hy3DClient._memory_block({}) == {
        "ram_total_gb": None, "ram_free_gb": None,
        "vram_total_gb": None, "vram_free_gb": None,
    }


# --------------------------------------------------------------------------- #
# progress events
# --------------------------------------------------------------------------- #

def _bare_tracker() -> ProgressTracker:
    """Tracker without the websocket thread."""
    tracker = ProgressTracker.__new__(ProgressTracker)
    tracker._lock = threading.Lock()
    tracker._events = {}
    tracker._stop = threading.Event()
    tracker._thread = threading.Thread(target=lambda: None)  # not started
    tracker._thread.start()
    tracker._thread.join()
    return tracker


def test_tracker_executing_and_progress():
    tracker = _bare_tracker()
    tracker._apply({"type": "executing", "data": {"prompt_id": "p1", "node": "5"}})
    tracker._apply({"type": "progress", "data": {"prompt_id": "p1", "node": "5",
                                                 "value": 3, "max": 6}})
    snap = tracker.snapshot("p1")
    assert snap["node"] == "5"
    assert (snap["step"], snap["steps"]) == (3, 6)
    assert snap["done"] == []

    tracker._apply({"type": "executing", "data": {"prompt_id": "p1", "node": "8"}})
    snap = tracker.snapshot("p1")
    assert snap["done"] == ["5"]  # previous node closed
    assert snap["node"] == "8"


def test_tracker_execution_end_and_cache():
    tracker = _bare_tracker()
    tracker._apply({"type": "execution_cached", "data": {"prompt_id": "p2", "nodes": ["1", "2"]}})
    tracker._apply({"type": "executing", "data": {"prompt_id": "p2", "node": None}})
    tracker._apply({"type": "execution_success", "data": {"prompt_id": "p2"}})
    snap = tracker.snapshot("p2")
    assert set(snap["done"]) >= {"1", "2"}
    assert snap["finished"] is True


def test_tracker_ignores_events_without_prompt_id():
    tracker = _bare_tracker()
    tracker._apply({"type": "executing", "data": {}})
    assert tracker.snapshot("p3") is None


def test_client_progress_percent(tmp_path, monkeypatch):
    client = Hy3DClient("http://fake")
    tracker = _bare_tracker()
    client._tracker = tracker

    job = "pct1"
    # nodes: KSampler (52) + Hy3DGenerateMesh (35)
    monkeypatch.setattr(
        Hy3DClient, "_state",
        staticmethod(lambda: {job: {"nodes": {"5": "KSampler", "10": "Hy3DGenerateMesh"}}}),
    )
    tracker._apply({"type": "executing", "data": {"prompt_id": job, "node": "5"}})
    tracker._apply({"type": "progress", "data": {"prompt_id": job, "node": "5",
                                                 "value": 3, "max": 6}})
    prog = client.progress(job)
    assert prog["stage"] == "KSampler"
    assert prog["percent"] == pytest.approx(round(100 * 52 * 0.5 / 87, 1))

    tracker._apply({"type": "executing", "data": {"prompt_id": job, "node": "10"}})
    prog = client.progress(job)
    assert prog["stage"] == "Hy3DGenerateMesh"
    assert prog["percent"] > 50
    client.close()


# --------------------------------------------------------------------------- #
# submit / free_memory with mocked transport
# --------------------------------------------------------------------------- #

class FakeHTTP:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kw):
        self.calls.append((url, kw))
        resp = self.responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp

    def close(self):
        pass


def _client_with_fakes(monkeypatch, responses, get_json=None):
    client = Hy3DClient("http://fake:8188")
    client._http = FakeHTTP(responses)
    if get_json is not None:
        monkeypatch.setattr(client, "_get", lambda path, **kw: get_json)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    return client


def test_submit_success(monkeypatch):
    client = _client_with_fakes(
        monkeypatch, [httpx.Response(200, json={"prompt_id": "abc"})])
    assert client.submit({"1": {"class_type": "X", "inputs": {}}}) == "abc"
    url, kw = client._http.calls[0]
    assert url.endswith("/prompt")
    assert kw["json"]["client_id"] == hy3d_client.CLIENT_ID


def test_submit_node_errors(monkeypatch):
    body = {"prompt_id": "abc", "node_errors": {"9": {"class_type": "Hy3DModelLoader",
                                                      "errors": [{"message": "no model"}]}}}
    client = _client_with_fakes(monkeypatch, [httpx.Response(200, json=body)])
    with pytest.raises(ComfyError, match="no model"):
        client.submit({})


def test_submit_http_error(monkeypatch):
    client = _client_with_fakes(
        monkeypatch, [httpx.Response(400, json={"error": {"message": "invalid graph"}})])
    with pytest.raises(ComfyError, match="invalid graph"):
        client.submit({})


def test_submit_connection_error(monkeypatch):
    client = _client_with_fakes(monkeypatch, [httpx.ConnectError("refused")])
    with pytest.raises(ComfyError, match="not reachable"):
        client.submit({})


def test_free_memory_reports_freed(monkeypatch):
    stats_seq = [
        {"system": {"ram_free": 4_000_000_000}, "devices": [{}]},   # before
        {"system": {"ram_free": 9_000_000_000}, "devices": [{}]},   # after
    ]
    calls = {"n": 0}

    def fake_get(path, **kw):
        if path == "/free":
            raise AssertionError("_get must not POST")
        value = stats_seq[min(calls["n"], len(stats_seq) - 1)]
        calls["n"] += 1
        return value

    client = _client_with_fakes(monkeypatch, [httpx.Response(200, json={"devices": 0})])
    monkeypatch.setattr(client, "_get", fake_get)
    out = client.free_memory()
    assert out["freed_ram_gb"] == pytest.approx(5.0)
    assert out["before"]["ram_free_gb"] == 4.0
    assert out["after"]["ram_free_gb"] == 9.0
    url, kw = client._http.calls[0]
    assert url.endswith("/free")
    assert kw["json"] == {"unload_models": True, "free_memory": True}


def test_free_memory_refused(monkeypatch):
    client = _client_with_fakes(
        monkeypatch, [httpx.Response(501, text="not implemented")],
        get_json={"system": {}, "devices": []})
    with pytest.raises(ComfyError, match="refused /free"):
        client.free_memory()


# --------------------------------------------------------------------------- #
# state file
# --------------------------------------------------------------------------- #

def test_remember_and_trim_state(tmp_path, monkeypatch):
    state_file = tmp_path / "jobs.json"
    monkeypatch.setattr(hy3d_client, "STATE_FILE", state_file)
    for i in range(205):
        Hy3DClient._remember(f"job-{i}", {"submitted_at": float(i)})
    state = Hy3DClient._state()
    assert len(state) == 200
    assert "job-0" not in state and "job-204" in state
    assert not (tmp_path / "jobs.tmp").exists()  # atomic write cleaned up


def test_state_broken_json_is_ignored(tmp_path, monkeypatch):
    state_file = tmp_path / "jobs.json"
    state_file.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(hy3d_client, "STATE_FILE", state_file)
    assert Hy3DClient._state() == {}


# --------------------------------------------------------------------------- #
# copy / paths
# --------------------------------------------------------------------------- #

def test_copy_result_to_directory(tmp_path, monkeypatch):
    client = Hy3DClient("http://fake")
    monkeypatch.setattr(client, "_output_dir", tmp_path / "comfy")
    source = tmp_path / "comfy" / "3D" / "model.glb"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"glb")

    dest_dir = tmp_path / "project" / "assets"
    copied = client.copy_result("3D/model.glb", str(dest_dir) + "/")
    assert Path(copied) == dest_dir / "model.glb"
    assert (dest_dir / "model.glb").read_bytes() == b"glb"

    copied_file = client.copy_result("3D/model.glb", str(tmp_path / "renamed.obj"))
    assert Path(copied_file).name == "renamed.obj"


def test_copy_result_missing_source(tmp_path, monkeypatch):
    client = Hy3DClient("http://fake")
    monkeypatch.setattr(client, "_output_dir", tmp_path)
    with pytest.raises(ComfyError, match="missing on disk"):
        client.copy_result("3D/nope.glb", str(tmp_path / "x.glb"))


def test_file_url_encoding():
    client = Hy3DClient("http://fake:8188")
    url = client.file_url("3D/модель name.glb")
    assert url.startswith("http://fake:8188/view?")
    assert "filename=" in url and "subfolder=3D" in url and "type=output" in url
