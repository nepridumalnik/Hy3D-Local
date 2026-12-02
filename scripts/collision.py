"""Generate collision proxies for a game-ready asset (Blender headless).

Two flavours:
- convex hull (`--type convex`, default): one convex shell (or one per part
  with --no-join), what engines use for cheap physics;
- simplified (`--type simplified`): decimated copy of the full mesh, for
  Unity MeshCollider or UE complex-as-simple.

Naming follows engine conventions so importers pick proxies automatically:
- `--naming ue`    -> `UCX_<Name>_00` (Unreal convex collision)
- `--naming unity` -> `<Name>_Col`   (common Unity convention)

Usage:
    blender -b -P scripts/collision.py -- in.glb collision.glb
    blender -b -P scripts/collision.py -- in.glb out_with_col.glb --embed --naming ue
    blender -b -P scripts/collision.py -- in.glb col.glb --type simplified --decimate-ratio 0.1

The proxies go to a separate GLB by default; with --embed the output contains
the render meshes plus the collision objects.
Machine-readable summary is printed as `COLLISION_RESULT <json>`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import bmesh
import bpy


def parse_args() -> argparse.Namespace:
    raw = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Generate collision proxies")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--type", dest="ctype", choices=("convex", "simplified"), default="convex")
    p.add_argument("--naming", choices=("ue", "unity"), default="ue")
    p.add_argument("--max-faces", type=int, default=64,
                   help="triangle budget per convex hull (0 = no limit)")
    p.add_argument("--decimate-ratio", type=float, default=0.1,
                   help="ratio for --type simplified")
    p.add_argument("--embed", action="store_true",
                   help="output file contains render meshes and collision proxies")
    p.add_argument("--no-join", action="store_true",
                   help="one hull per part instead of a single hull around everything")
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


def decimate_to(obj, max_tris: int) -> None:
    current = sum(len(p.vertices) - 2 for p in obj.data.polygons)
    if not max_tris or current <= max_tris:
        return
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new("DECIMATE", "DECIMATE")
    mod.ratio = max(max_tris / current, 0.001)
    mod.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=mod.name)


def triangulate(obj) -> None:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="SHORT_EDGE",
                          ngon_method="BEAUTY")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    obj.data.update()
    bm.free()


def link(obj) -> None:
    bpy.context.scene.collection.objects.link(obj)


def make_hull(sources, name: str, max_faces: int):
    """Convex hull of all source meshes (world space) as a new triangulated object."""
    bm = bmesh.new()
    for src in sources:
        tmp = bmesh.new()
        tmp.from_mesh(src.data)
        tmp.transform(src.matrix_world)
        existing = {v.co[:] for v in bm.verts}
        for v in tmp.verts:
            if v.co[:] not in existing:
                bm.verts.new(v.co)
        tmp.free()
    res = bmesh.ops.convex_hull(bm, input=list(bm.verts))
    interior = {g for key in ("geom_interior", "geom_redundant", "geom_duplicate")
                for g in res.get(key, []) if isinstance(g, bmesh.types.BMVert)}
    if interior:
        bmesh.ops.delete(bm, geom=list(interior), context="VERTS")
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    link(obj)
    triangulate(obj)
    decimate_to(obj, max_faces)
    return obj


def make_simplified(source, name: str, ratio: float):
    copy = source.copy()
    copy.data = source.data.copy()
    copy.name = name
    copy.data.name = name
    link(copy)
    bpy.ops.object.select_all(action="DESELECT")
    copy.select_set(True)
    bpy.context.view_layer.objects.active = copy
    mod = copy.modifiers.new("DECIMATE", "DECIMATE")
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    return copy


def proxy_name(naming: str, base: str, index: int) -> str:
    if naming == "ue":
        return f"UCX_{base}_{index:02d}"
    return f"{base}_Col" if index == 0 else f"{base}_Col{index:02d}"


def main() -> int:
    args = parse_args()
    started = time.time()
    meshes = import_mesh(args.input)
    render_names = [m.name for m in meshes]
    base = Path(args.input).stem or "asset"

    sources = meshes if args.no_join else [join(meshes)]
    proxies = []
    for i, src in enumerate(sources):
        name = proxy_name(args.naming, base if len(sources) == 1 else src.name, i)
        if args.ctype == "convex":
            # one hull per part when --no-join, but the hull spans each part's world space
            proxies.append(make_hull([src], name, args.max_faces))
        else:
            proxies.append(make_simplified(src, name, args.decimate_ratio))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for p in proxies:
        p.select_set(True)
    if args.embed:
        for o in sources:
            o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(out), export_format="GLB", use_selection=True,
                              export_apply=False)

    report = {
        "input": args.input,
        "output": str(out),
        "type": args.ctype,
        "naming": args.naming,
        "embed": args.embed,
        "seconds": round(time.time() - started, 2),
        "render_meshes": render_names,
        "proxies": [
            {"name": p.name, "tris": tri_count(p),
             "dims": [round(v, 3) for v in (p.dimensions[i] for i in range(3))]}
            for p in proxies
        ],
    }
    print("COLLISION_RESULT " + json.dumps(report))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"COLLISION_ERROR {type(exc).__name__}: {exc}")
        raise SystemExit(2)
