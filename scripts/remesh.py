"""Local remesh for AI-generated meshes (Blender headless, no addons).

Turns a 40k-triangle watertight "triangle soup" from Hunyuan3D into a uniform
quad mesh that is usable for rigging and texturing.

Pipeline (default, ``--method auto``):
    import -> clean -> QuadriFlow -> fill holes -> smooth -> export
If QuadriFlow refuses the input (it requires a manifold mesh with consistent
normals), a voxel remesh is used as a pre-pass and QuadriFlow is retried; if it
still refuses, the voxel result is kept.

Examples:
    blender -b -P scripts/remesh.py -- in.glb out.glb
    blender -b -P scripts/remesh.py -- in.glb out.glb --faces 12000
    blender -b -P scripts/remesh.py -- in.glb out.glb --method voxel
    blender -b -P scripts/remesh.py -- in.glb out.glb --unwrap --faces 8000

Notes:
- QuadriFlow produces isotropic quads, not hand-crafted edge loops: good enough
  for automatic weights, but shoulders/knees of characters still need cleanup.
- Existing UVs are destroyed; pass ``--unwrap`` for a quick Smart UV Project.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import bmesh
import bpy


def parse_args() -> argparse.Namespace:
    raw = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Remesh a GLB/OBJ into quad topology")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--faces", type=int, default=6000, help="target quad faces")
    p.add_argument("--method", choices=("auto", "quadriflow", "voxel"), default="auto")
    p.add_argument("--voxel-size", type=float, default=None,
                   help="override voxel size (default: derived from area and --faces)")
    p.add_argument("--unwrap", action="store_true", help="run Smart UV Project after remesh")
    p.add_argument("--flat", action="store_true", help="flat shading (default: smooth)")
    p.add_argument("--no-fill", action="store_true", help="do not fill QuadriFlow holes")
    p.add_argument("--merge-dist", type=float, default=1e-4,
                   help="merge-by-distance threshold before remeshing")
    return p.parse_args(raw)


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_mesh(path: str):
    if path.lower().endswith((".obj",)):
        bpy.ops.wm.obj_import(filepath=path)
    else:
        bpy.ops.import_scene.gltf(filepath=path)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"no mesh found in {path}")
    if len(meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
        meshes = [bpy.context.object]
    obj = meshes[0]
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    return obj


def surface_area(obj) -> float:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    area = sum(f.calc_area() for f in bm.faces)
    bm.free()
    return area


def stats(obj) -> dict:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    out = {
        "polygons": len(bm.faces),
        "quads": sum(1 for f in bm.faces if len(f.verts) == 4),
        "tris": sum(1 for f in bm.faces if len(f.verts) == 3),
        "ngons": sum(1 for f in bm.faces if len(f.verts) > 4),
        "boundary_edges": sum(1 for e in bm.edges if e.is_boundary),
        "nonmanifold_edges": sum(1 for e in bm.edges if not e.is_manifold),
        "faces_over_2": sum(1 for f in bm.faces for e in f.edges if len(e.link_faces) > 2),
    }
    bm.free()
    return out


def clean(obj, merge_dist: float) -> None:
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=merge_dist)
    bpy.ops.mesh.delete_loose()
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")


def quadriflow(obj, faces: int) -> bool:
    result = bpy.ops.object.quadriflow_remesh(
        mode="FACES",
        target_faces=faces,
        use_mesh_symmetry=True,
        use_preserve_sharp=True,
        use_preserve_boundary=False,
        smooth_normals=False,
        seed=0,
    )
    return result == {"FINISHED"}


def voxel(obj, size: float) -> None:
    obj.data.remesh_voxel_size = size
    obj.data.remesh_voxel_adaptivity = 0.0
    obj.data.use_remesh_preserve_volume = True
    bpy.ops.object.voxel_remesh()


def fill_holes(obj) -> None:
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.fill_holes(sides=0)
    bpy.ops.mesh.delete_loose()
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")


def unwrap(obj) -> None:
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.002)
    bpy.ops.object.mode_set(mode="OBJECT")


def main() -> int:
    args = parse_args()
    started = time.time()
    reset_scene()
    obj = import_mesh(args.input)
    before = stats(obj)
    area = surface_area(obj)

    clean(obj, args.merge_dist)
    voxel_size = args.voxel_size or math.sqrt(area / max(args.faces, 100))
    used = "none"

    if args.method in ("auto", "quadriflow"):
        if quadriflow(obj, args.faces):
            used = "quadriflow"
        elif args.method == "auto":
            print(f"[remesh] QuadriFlow refused the mesh; voxel prepass at {voxel_size:.4f}")
            voxel(obj, voxel_size)
            clean(obj, 1e-5)
            if quadriflow(obj, args.faces):
                used = "voxel+quadriflow"
            else:
                used = "voxel"
        else:
            raise RuntimeError("QuadriFlow refused the mesh; try --method auto or voxel")

    if args.method == "voxel" or used == "voxel":
        if used == "none":
            voxel(obj, voxel_size)
        used = "voxel"

    if used.startswith("quadriflow") and not args.no_fill:
        fill_holes(obj)

    if args.unwrap:
        unwrap(obj)

    if not args.flat:
        for poly in obj.data.polygons:
            poly.use_smooth = True

    after = stats(obj)
    bpy.ops.export_scene.gltf(filepath=args.output, export_format="GLB", use_selection=True)

    report = {
        "input": args.input,
        "output": args.output,
        "method": used,
        "voxel_size": round(voxel_size, 5) if used != "quadriflow" else None,
        "target_faces": args.faces,
        "seconds": round(time.time() - started, 2),
        "before": before,
        "after": after,
        "unwrapped": args.unwrap,
    }
    print("REMESH_RESULT " + json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())