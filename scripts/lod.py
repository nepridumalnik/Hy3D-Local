"""Generate LOD levels from a game-ready asset (Blender headless).

Decimates copies of the mesh with the Collapse modifier, which keeps the UV
layer (loop data survives collapse). Levels are named `<base>_LOD1`.. by
convention so engines/tools pick them by suffix.

Usage:
    blender -b -P scripts/lod.py -- in.glb out_lods.glb
    blender -b -P scripts/lod.py -- in.glb out_lods.glb --levels 3 --ratios 0.5 0.25 0.1
    blender -b -P scripts/lod.py -- in.glb lods/ --split        # one file per LOD
    blender -b -P scripts/lod.py -- in.glb out.glb --embed      # LODs next to the source

Behaviour:
- multiple mesh parts are joined first (unless --no-join), skinned meshes
  are refused: decimate does not preserve vertex groups reliably;
- LOD0 is the (joined) original;
- a level is skipped if decimate fails to reduce it (report says so).

Machine-readable summary is printed as `LOD_RESULT <json>`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import bmesh
import bpy

DEFAULT_RATIOS = (0.5, 0.25, 0.125)


def parse_args() -> argparse.Namespace:
    raw = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Generate LOD levels via decimate")
    p.add_argument("input")
    p.add_argument("output", help="GLB file, or a directory with --split")
    p.add_argument("--levels", type=int, default=3, help="number of LOD levels (1..5)")
    p.add_argument("--ratios", type=float, nargs="*", default=None,
                   help=f"explicit ratios per level (default: halving, starts {DEFAULT_RATIOS[0]})")
    p.add_argument("--split", action="store_true", help="write one GLB per LOD")
    p.add_argument("--embed", action="store_true",
                   help="treat input as LOD0 and only add generated levels to the output")
    p.add_argument("--no-join", action="store_true", help="decimate each part separately")
    p.add_argument("--name", default=None, help="base object name (default: input stem)")
    return p.parse_args(raw)


def import_mesh(path: str):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    suffix = path.lower().rsplit(".", 1)[-1]
    if suffix in ("glb", "gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif suffix == "obj":
        bpy.ops.wm.obj_import(filepath=path)
    elif suffix == "fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        raise RuntimeError(f"unsupported format: {suffix}")
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    helper_meshes = {
        pb.custom_shape for arm in armatures for pb in arm.pose.bones
        if pb.custom_shape is not None
    }
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and o not in helper_meshes]
    if not meshes:
        raise RuntimeError(f"no mesh found in {path}")
    if armatures or any(o.vertex_groups for o in meshes):
        raise RuntimeError("skinned mesh: decimate does not preserve vertex groups; "
                           "generate LODs before rigging")
    return meshes


def join(meshes):
    if len(meshes) == 1:
        return meshes[0]
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.join()
    return bpy.context.object


def tri_count(obj) -> int:
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


def uv_count(obj) -> int:
    return len(obj.data.uv_layers)


def make_decimated(source, name: str, ratio: float):
    """Duplicate the source object, apply a decimate modifier, return the copy."""
    source_obj, _ = source
    copy = source_obj.copy()
    copy.data = source_obj.data.copy()
    copy.name = name
    copy.data.name = name
    bpy.context.scene.collection.objects.link(copy)
    bpy.ops.object.select_all(action="DESELECT")
    copy.select_set(True)
    bpy.context.view_layer.objects.active = copy
    mod = copy.modifiers.new("DECIMATE", "DECIMATE")
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    try:
        bpy.ops.object.modifier_apply(modifier=mod.name)
    except RuntimeError:
        bpy.data.objects.remove(copy, do_unlink=True)
        return None
    if tri_count(copy) >= tri_count(source_obj):
        bpy.data.objects.remove(copy, do_unlink=True)
        return None
    return copy


def export_selection(path: str) -> None:
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True,
                              export_apply=True)


def main() -> int:
    args = parse_args()
    started = time.time()
    meshes = import_mesh(args.input)
    base = args.name or Path(args.input).stem or "asset"

    if args.no_join:
        sources = [(m, m.name) for m in meshes]
    else:
        joined = join(meshes)
        joined.name = base
        sources = [(joined, base)]

    ratios = args.ratios or [DEFAULT_RATIOS[i % len(DEFAULT_RATIOS)] if i < len(DEFAULT_RATIOS)
                             else DEFAULT_RATIOS[-1] / 2 ** (i - len(DEFAULT_RATIOS) + 1)
                             for i in range(args.levels)]
    ratios = ratios[:args.levels]

    levels = [{"name": src.name, "tris": tri_count(src), "uv_layers": uv_count(src)}
              for src, _ in sources]
    generated = []

    for i, ratio in enumerate(ratios, start=1):
        level_objs = []
        for src, src_name in sources:
            name = f"{src_name}_LOD{i}"
            lod = make_decimated((src, src_name), name, ratio)
            if lod is not None:
                level_objs.append(lod)
        if not level_objs:
            continue
        generated.append({"name": f"LOD{i}", "ratio": ratio, "objects": [o.name for o in level_objs],
                          "tris": sum(tri_count(o) for o in level_objs),
                          "uv_layers": min(uv_count(o) for o in level_objs)})

    out = Path(args.output)
    files = []
    keep = [o for o, _ in sources] if not args.embed else []

    if args.split:
        out.mkdir(parents=True, exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        for o in keep:
            o.select_set(True)
        if keep:
            f = out / f"{base}_LOD0.glb"
            export_selection(str(f))
            files.append(str(f))
        for i in range(1, args.levels + 1):
            objs = [o for o in bpy.data.objects if o.type == "MESH" and o.name.endswith(f"_LOD{i}")]
            if not objs:
                continue
            bpy.ops.object.select_all(action="DESELECT")
            for o in objs:
                o.select_set(True)
            f = out / f"{base}_LOD{i}.glb"
            export_selection(str(f))
            files.append(str(f))
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        for o in bpy.data.objects:
            if o.type == "MESH" and (o in keep or "_LOD" in o.name):
                o.select_set(True)
        export_selection(str(out))
        files.append(str(out))

    report = {
        "input": args.input,
        "output": str(out),
        "files": files,
        "seconds": round(time.time() - started, 2),
        "base": base,
        "lod0": levels,
        "levels": generated,
        "tris_total": sum(l["tris"] for l in levels) + sum(l["tris"] for l in generated),
    }
    print("LOD_RESULT " + json.dumps(report))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"LOD_ERROR {type(exc).__name__}: {exc}")
        raise SystemExit(2)
