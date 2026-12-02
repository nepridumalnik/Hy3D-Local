"""Deterministic transform/geometry normalizer for game-ready assets.

Fixes the things an engine import cares about, without touching the shape:
scale to metres, axis yaw, origin to base centre, applied transforms,
loose/degenerate cleanup and optional triangulation.

Usage:
    blender -b -P scripts/normalize_asset.py -- in.glb out.glb
    blender -b -P scripts/normalize_asset.py -- in.glb out.glb --target-height 0.8
    blender -b -P scripts/normalize_asset.py -- in.glb out.glb --yaw 90 --triangulate
    blender -b -P scripts/normalize_asset.py -- in.glb out.glb --weld-dist 1e-4 --fill-holes

Machine-readable summary is printed as `NORMALIZE_RESULT <json>`.

Defaults (all can be turned off):
- delete loose vertices/edges,
- recalculate normals outward,
- join mesh parts into a single object (unless an armature exists),
- remove extra objects that are not meshes (lights, cameras, helpers).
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
    p = argparse.ArgumentParser(description="Normalize a 3D asset for engine import")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--target-height", type=float, default=None,
                   help="rescale uniformly so the asset is this many metres tall")
    p.add_argument("--yaw", type=float, default=0.0,
                   help="rotation around Z in degrees (axis convention per engine)")
    p.add_argument("--triangulate", action="store_true",
                   help="convert quads/ngons to triangles on export")
    p.add_argument("--unwrap", action="store_true",
                   help="smart UV project (only when the mesh has no usable UVs)")
    p.add_argument("--force-unwrap", action="store_true",
                   help="smart UV project even if UVs exist (repacks 0..1 violations)")
    p.add_argument("--weld-dist", type=float, default=None,
                   help="merge vertices closer than this distance (e.g. 1e-4)")
    p.add_argument("--fill-holes", action="store_true",
                   help="fill holes on non-manifold boundaries")
    p.add_argument("--no-join", action="store_true", help="keep mesh parts separate")
    p.add_argument("--no-cleanup", action="store_true",
                   help="skip loose-vertex and normal-direction cleanup")
    p.add_argument("--keep-extras", action="store_true",
                   help="keep non-mesh objects (lights, cameras, empties)")
    return p.parse_args(raw)


def import_mesh(path: str) -> None:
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


def asset_meshes():
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    helper_meshes = {
        pb.custom_shape
        for arm in armatures
        for pb in arm.pose.bones
        if pb.custom_shape is not None
    }
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and o not in helper_meshes]
    return armatures, meshes


def remove_extras(armatures, meshes) -> list[str]:
    keep = set(armatures) | set(meshes)
    removed = []
    for obj in list(bpy.data.objects):
        if obj not in keep:
            name = obj.name
            bpy.data.objects.remove(obj, do_unlink=True)
            removed.append(name)
    return removed


def join_meshes(meshes):
    if len(meshes) <= 1:
        return meshes[0]
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.join()
    return bpy.context.object


def apply_transforms(obj) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def cleanup(obj, weld_dist, fill_holes) -> dict:
    """bmesh-based deterministic cleanup: weld, loose removal, normals, holes."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    actions = {}
    if weld_dist:
        before = len(bm.verts)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=weld_dist)
        actions["welded_vertices"] = before - len(bm.verts)
    loose = [v for v in bm.verts if not v.link_faces]
    loose += [e for e in bm.edges if not e.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    actions["removed_loose"] = len(loose)
    degenerate = [f for f in bm.faces if f.calc_area() < 1e-12]
    if degenerate:
        bmesh.ops.delete(bm, geom=degenerate, context="FACES")
    actions["removed_degenerate"] = len(degenerate)
    if fill_holes:
        boundaries = [e for e in bm.edges if e.is_boundary]
        if boundaries:
            bmesh.ops.holes_fill(bm, edges=boundaries, sides=0)
        actions["filled_boundary_edges"] = len(boundaries)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()
    bm.to_mesh(obj.data)
    obj.data.update()
    bm.free()
    return actions


def world_bounds(obj):
    # bound_box is stale until the depsgraph re-evaluates the object
    bpy.context.view_layer.update()
    from mathutils import Vector

    lo = [math.inf] * 3
    hi = [-math.inf] * 3
    for corner in obj.bound_box:
        v = obj.matrix_world @ Vector(corner)
        for i in range(3):
            lo[i] = min(lo[i], v[i])
            hi[i] = max(hi[i], v[i])
    return lo, hi


def rescale(obj, target_height: float) -> float:
    lo, hi = world_bounds(obj)
    height = hi[2] - lo[2]
    if height <= 0:
        raise RuntimeError("degenerate bounding box; cannot rescale")
    scale = target_height / height
    obj.scale = (scale, scale, scale)
    return scale


def rotate_yaw(obj, degrees: float) -> None:
    obj.rotation_euler.z += math.radians(degrees)


def origin_to_base_centre(obj) -> dict:
    """Shift the asset so its pivot ends up at world origin == centre of its base."""
    lo, hi = world_bounds(obj)
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    before = tuple(obj.matrix_world.translation)
    # moving location by -delta moves the geometry so bbox becomes centred, z from 0
    obj.location = (obj.location.x - cx, obj.location.y - cy, obj.location.z - lo[2])
    apply_transforms(obj)
    lo, hi = world_bounds(obj)
    return {
        "before": [round(v, 4) for v in before],
        "after": [round(v, 4) for v in obj.matrix_world.translation],
        "bounds_after": [[round(v, 4) for v in lo], [round(v, 4) for v in hi]],
    }


def triangulate(obj) -> None:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="SHORT_EDGE",
                          ngon_method="BEAUTY")
    bm.to_mesh(obj.data)
    obj.data.update()
    bm.free()


def unwrap(obj) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.002)
    bpy.ops.object.mode_set(mode="OBJECT")


def mesh_stats(obj) -> dict:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    out = {
        "vertices": len(bm.verts),
        "polygons": len(bm.faces),
        "triangle_faces": sum(len(f.verts) - 2 for f in bm.faces),
    }
    bm.free()
    return out


def export(obj, path: str) -> None:
    suffix = path.lower().rsplit(".", 1)[-1]
    bpy.ops.object.select_all(action="DESELECT")
    for o in bpy.data.objects:
        if o.type in ("MESH", "ARMATURE"):
            o.select_set(True)
    if suffix in ("glb", "gltf"):
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True,
                                  export_apply=True)
    elif suffix == "obj":
        bpy.ops.wm.obj_export(filepath=path, export_selected_objects=True)
    elif suffix == "fbx":
        bpy.ops.export_scene.fbx(filepath=path, use_selection=True, apply_scale_options="FBX_SCALE_ALL")
    else:
        raise RuntimeError(f"unsupported output format: {suffix}")


def main() -> int:
    args = parse_args()
    started = time.time()
    import_mesh(args.input)
    armatures, meshes = asset_meshes()
    if not meshes:
        raise RuntimeError(f"no mesh found in {args.input}")

    actions = {}
    removed = [] if args.keep_extras else remove_extras(armatures, meshes)
    if removed:
        actions["removed_extras"] = removed

    skinned = any(obj.vertex_groups for obj in meshes)
    if len(meshes) > 1 and not args.no_join and not armatures and not skinned:
        obj = join_meshes(meshes)
        actions["joined_objects"] = len(meshes)
    else:
        obj = meshes[0]

    before_stats = mesh_stats(obj)
    before_lo, before_hi = world_bounds(obj)
    before_dims = [round(before_hi[i] - before_lo[i], 4) for i in range(3)]

    if not args.no_cleanup:
        actions.update(cleanup(obj, args.weld_dist, args.fill_holes))

    for o in meshes if args.no_join else [obj]:
        apply_transforms(o)
    actions["applied_transforms"] = True

    if args.target_height:
        actions["scale_factor"] = round(rescale(obj, args.target_height), 6)
    if args.yaw:
        rotate_yaw(obj, args.yaw)
    origin_to_base_centre(obj)
    actions["origin"] = "base centre"

    if args.triangulate:
        triangulate(obj)
        actions["triangulated"] = True

    if (args.unwrap and not obj.data.uv_layers) or args.force_unwrap:
        unwrap(obj)
        actions["unwrapped"] = True

    after_lo, after_hi = world_bounds(obj)
    after_dims = [round(after_hi[i] - after_lo[i], 4) for i in range(3)]

    export(obj, args.output)

    report = {
        "input": args.input,
        "output": args.output,
        "seconds": round(time.time() - started, 2),
        "target_height": args.target_height,
        "before": {"dims": before_dims, **before_stats},
        "after": {"dims": after_dims, **mesh_stats(obj)},
        "actions": actions,
    }
    print("NORMALIZE_RESULT " + json.dumps(report))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - single line, no traceback into Blender
        print(f"NORMALIZE_ERROR {type(exc).__name__}: {exc}")
        raise SystemExit(2)
