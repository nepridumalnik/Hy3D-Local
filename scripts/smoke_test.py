#!/usr/bin/env python3
"""End-to-end smoke test of the local Hy3D pipeline against a live ComfyUI.

Runs the path a real user takes and fails loudly at the first broken link:

    server_status -> image -> 3D (fixed fixture) -> wait -> file checks
    -> validate_asset.py (if Blender is on PATH)

Usage:
    python scripts/smoke_test.py                    # needs ComfyUI running
    python scripts/smoke_test.py --url http://127.0.0.1:8188 --timeout 900
    python scripts/smoke_test.py --keep             # don't delete the test output

Exit codes: 0 ok, 1 failure (message says which step broke).
Not part of CI (no ComfyUI/GPU there); run it before releases and after
updating ComfyUI, the wrapper, or the workflow graph.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "mcp"))

from hy3d_client import ComfyError, GenerationParams, Hy3DClient  # noqa: E402

FIXTURE = REPO / "tests" / "fixtures" / "reference_prop.png"


class Smoke:
    def __init__(self) -> None:
        self.failed = False
        self.timings: dict[str, float] = {}

    def step(self, name: str, ok: bool, detail: str = "") -> None:
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))
        if not ok:
            self.failed = True

    def timed(self, name: str, fn):
        start = time.time()
        result = fn()
        self.timings[name] = round(time.time() - start, 1)
        print(f"       {name}: {self.timings[name]}s")
        return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default=None, help="ComfyUI URL (default: env or :8188)")
    ap.add_argument("--timeout", type=int, default=900, help="generation timeout, s")
    ap.add_argument("--skip-validation", action="store_true", help="do not call Blender")
    ap.add_argument("--keep", action="store_true", help="keep the generated GLB")
    args = ap.parse_args()

    smoke = Smoke()
    if not FIXTURE.exists():
        smoke.step("fixture", False, f"missing {FIXTURE}")
        return 1

    client = Hy3DClient(args.url)
    try:
        # 1. server reachable, right nodes installed
        try:
            status = client.server_status()
        except ComfyError as exc:
            smoke.step("server_status", False, str(exc))
            return 1
        smoke.step(
            "server_status",
            status.get("nodes_ok", False),
            f"ComfyUI {status.get('comfyui_version')}, "
            f"queue running={status['queue']['running']} pending={status['queue']['pending']}"
            + (f", missing nodes: {status['missing_nodes']}" if status["missing_nodes"] else ""),
        )
        if smoke.failed:
            return 1

        # 2. image -> 3D on the fixed fixture (deterministic seed)
        params = GenerationParams(seed=20261126, filename_prefix="3D/hy3d_smoketest")
        job = smoke.timed(
            "submit",
            lambda: client.start_image_to_3d(params, FIXTURE),
        )
        final = smoke.timed(
            "generate",
            lambda: client.wait(job["job_id"], timeout=args.timeout),
        )
        smoke.step("generation", final["state"] == "completed",
                   final.get("error", final.get("state", "")))
        if smoke.failed:
            return 1

        # 3. result file exists and is a plausible GLB
        result = final["result"]
        path = Path(result["path"])
        size = path.stat().st_size if path.exists() else 0
        smoke.step(
            "output file",
            path.exists() and size > 100_000,
            f"{path} ({size} bytes)",
        )

        # 4. validator via Blender (optional)
        if not args.skip_validation and path.exists():
            blender = shutil.which("blender")
            if not blender:
                print("[SKIP] validator — blender not on PATH")
            else:
                proc = subprocess.run(
                    [blender, "-b", "-P", str(REPO / "scripts" / "validate_asset.py"),
                     "--", str(path)],
                    capture_output=True, text=True, timeout=300,
                )
                line = next(
                    (l for l in proc.stdout.splitlines() if l.startswith("VALIDATION_RESULT")),
                    "",
                )
                report = {}
                if line:
                    try:
                        report = json.loads(line.split(" ", 1)[1])
                    except json.JSONDecodeError:
                        pass
                errors = report.get("errors", [])
                smoke.step(
                    "validator",
                    proc.returncode == 0,
                    f"{len(errors)} errors, {len(report.get('warnings', []))} warnings"
                    if report else f"exit {proc.returncode}: {proc.stderr[-200:]}",
                )
                for err in errors[:5]:
                    print(f"       error: {err}")

        # 5. cleanup test artifact
        if path.exists() and not args.keep:
            path.unlink()
            smoke.step("cleanup", True, f"removed {path.name}")

        print(f"\nTotal: {round(sum(smoke.timings.values()), 1)}s "
              f"({', '.join(f'{k} {v}s' for k, v in smoke.timings.items())})")
        print("SMOKE OK" if not smoke.failed else "SMOKE FAILED")
        return 0 if not smoke.failed else 1
    except ComfyError as exc:
        smoke.step("pipeline", False, str(exc))
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
