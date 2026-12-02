"""Validate a game-ready asset (GLB/GLTF/OBJ/FBX) headlessly in Blender.

Checks the things that usually break after AI generation and break imports in
engines: topology, normals, UVs, materials, scale/origin and skinning.

Usage:
    blender -b -P scripts/validate_asset.py -- model.glb
    blender -b -P scripts/validate_asset.py -- model.glb --strict --max-tris 60000
    blender -b -P scripts/validate_asset.py -- model.glb --json report.json --quiet

Exit code: 0 = ok (warnings allowed), 1 = errors (or warnings with --strict),
2 = the validator itself failed (Blender propagates SystemExit).

The machine-readable report is also printed as `VALIDATION_RESULT <json>`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np


def parse_args() -> argparse.Namespace:
    raw = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Validate a 3D asset")
    p.add_argument("input")
    p.add_argument("--json", dest="json_path", default=None, help="write report here")
    p.add_argument("--strict", action="store_true", help="treat warnings as errors")
    p.add_argument("--quiet", action="store_true", help="only VALIDATION_RESULT line")
    p.add_argument("--max-tris", type=int, default=100_000)
    p.add_argument("--max-materials", type=int, default=8)
    p.add_argument("--max-texture", type=int, default=4096, help="max texture edge, px")
    p.add_argument("--max-parts", type=int, default=1, help="allowed mesh islands")
    p.add_argument("--require-uv", action="store_true")
    p.add_argument("--require-manifold", action="store_true")
    p.add_argument("--target-height", type=float, default=None,
                   help="expected height in metres; reports the needed scale")
    p.add_argument("--expect-quads", action="store_true",
                   help="warn when the asset has no quads (use on OBJ or pre-export data)")
    p.add_argument("--no-origin-check", action="store_true")
    return p.parse_args(raw)


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def add(self, check_id: str, status: str, message: str) -> None:
        self.checks.append({"id": check_id, "status": status, "message": message})

    def ok(self, check_id: str, message: str) -> None:
        self.add(check_id, "ok", message)

    def warn(self, check_id: str, message: str) -> None:
        self.add(check_id, "warn", message)

    def error(self, check_id: str, message: str) -> None:
        self.add(check_id, "error", message)

    def count(self, status: str) -> int:
        return sum(1 for c in self.checks if c["status"] == status)


# Which fixer can repair each check: step id, action text, and whether it is
# automatic, needs a human, or is unfixable. postprocess.py drives its plan
# from the step ids; STEP_ORDER is the only safe execution order (normalize
# first, remesh destroys UVs so unwrap must come last).
STEP_ORDER = ("normalize", "remesh", "unwrap")
CHECK_FIX = {
    "mesh.present": ("fatal", None, "asset has no geometry"),
    "geometry.finite": ("fatal", None, "coordinates are corrupted"),
    "geometry.degenerate": ("auto", "normalize", "remove zero-area faces (normalize --cleanup)"),
    "geometry.manifold": ("auto", "normalize", "weld doubles and delete loose geometry"),
    "geometry.loose": ("auto", "normalize", "delete loose vertices/edges"),
    "geometry.normals": ("auto", "normalize", "recalculate normals outward"),
    "size.units": ("auto", "normalize", "rescale to metres via --target-height"),
    "size.target": ("auto", "normalize", "rescale via --target-height"),
    "transform.scale": ("auto", "normalize", "apply object transforms"),
    "transform.origin": ("auto", "normalize", "move origin to base centre"),
    "scene.extras": ("auto", "normalize", "remove non-mesh helper objects"),
    "geometry.closed": ("auto", "remesh", "voxel remesh closes the surface"),
    "budget.tris": ("auto", "remesh", "remesh/decimate below the triangle budget"),
    "topology.quads": ("auto", "remesh", "run scripts/remesh.py for quad topology"),
    "uv.present": ("auto", "unwrap", "smart UV project (remesh --unwrap)"),
    "uv.bounds": ("auto", "unwrap", "pack UVs into 0..1"),
    "uv.degenerate": ("auto", "unwrap", "re-unwrap degenerate UV islands"),
    "geometry.islands": ("manual", None, "merge or delete parts by hand"),
    "materials.present": ("manual", None, "assign a material"),
    "materials.count": ("manual", None, "merge materials"),
    "textures.missing": ("manual", None, "restore texture files"),
    "textures.size": ("manual", None, "downscale textures (bake step, stage 2)"),
    "rig.armature": ("manual", None, "armature issue; stage 3 rig presets"),
    "rig.modifier": ("manual", None, "add the armature modifier"),
    "rig.skin": ("manual", None, "skin the mesh (stage 3)"),
    "rig.weights": ("manual", None, "weight painting needed (stage 3)"),
    "rig.influences": ("manual", None, "limit to 4 bone influences (stage 3)"),
    "rig.normalized": ("manual", None, "normalize skin weights (stage 3)"),
}


def load(path: str):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    suffix = Path(path).suffix.lower()
    if suffix in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif suffix == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    elif suffix == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        raise RuntimeError(f"unsupported format: {suffix}")


def mesh_stats(obj) -> dict:
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)

    # glTF/OBJ store vertices split at UV and normal seams, so the imported mesh
    # looks like thousands of islands. Weld a copy and run topology checks there.
    welded = bm.copy()
    raw_vertices = len(welded.verts)
    bmesh.ops.remove_doubles(welded, verts=welded.verts, dist=1e-4)
    split_vertices = raw_vertices - len(welded.verts)
    welded.verts.ensure_lookup_table()

    xyz = np.array([v.co[:] for v in welded.verts], dtype=np.float64)
    finite = bool(np.isfinite(xyz).all()) if len(xyz) else True

    degenerate = sum(1 for f in welded.faces if f.calc_area() < 1e-12)
    nonmanifold = sum(1 for e in welded.edges if not e.is_manifold)
    boundary = sum(1 for e in welded.edges if e.is_boundary)
    loose_verts = sum(1 for v in welded.verts if not v.link_faces)

    # connected components (union-find over edges)
    parent = list(range(len(welded.verts)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for edge in welded.edges:
        a, b = find(edge.verts[0].index), find(edge.verts[1].index)
        if a != b:
            parent[b] = a
    islands = len({find(i) for i in range(len(welded.verts))})

    signed_volume = 0.0
    for f in welded.faces:
        if len(f.verts) < 3:
            continue
        a, b, c = (v.co for v in f.verts[:3])
        signed_volume += a.dot(b.cross(c)) / 6.0

    uv_outside = 0
    uv_zero_area = 0
    if me.uv_layers.active:
        uv = np.array([[loop.uv[0], loop.uv[1]] for loop in me.uv_layers.active.data])
        if len(uv):
            uv_outside = int(((uv < -1e-4) | (uv > 1 + 1e-4)).any(axis=1).sum())
        for poly in me.polygons:
            if poly.area > 0 and _uv_area(me.uv_layers.active, poly) < 1e-12:
                uv_zero_area += 1

    out = {
        "vertices": len(welded.verts),
        "raw_vertices": raw_vertices,
        "edges": len(welded.edges),
        "polygons": len(welded.faces),
        "quads": sum(1 for f in welded.faces if len(f.verts) == 4),
        "tris": sum(1 for f in welded.faces if len(f.verts) == 3),
        "ngons": sum(1 for f in welded.faces if len(f.verts) > 4),
        "triangle_faces": sum(len(f.verts) - 2 for f in welded.faces),
        "nonmanifold_edges": nonmanifold,
        "boundary_edges": boundary,
        "degenerate_faces": degenerate,
        "loose_vertices": loose_verts,
        "split_vertices": split_vertices,
        "islands": islands,
        "finite": finite,
        "signed_volume": round(signed_volume, 6),
        "uv_layers": [layer.name for layer in me.uv_layers],
        "uv_outside_loops": uv_outside,
        "uv_zero_area_faces": uv_zero_area,
    }
    welded.free()
    bm.free()
    return out


def _uv_area(layer, poly) -> float:
    coords = [layer.data[i].uv for i in poly.loop_indices]
    area = 0.0
    for i in range(1, len(coords) - 1):
        a, b, c = coords[0], coords[i], coords[i + 1]
        area += abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)) * 0.5
    return area


def skin_stats(obj) -> dict | None:
    if not obj.vertex_groups:
        return None
    unweighted = 0
    over_limit = 0
    bad_sum = 0
    for vert in obj.data.vertices:
        influences = [g.weight for g in vert.groups if g.weight > 1e-6]
        total = sum(influences)
        if total < 1e-4:
            unweighted += 1
        if len(influences) > 4:
            over_limit += 1
        if influences and abs(total - 1.0) > 0.02:
            bad_sum += 1
    modifiers = [m.type for m in obj.modifiers]
    return {
        "vertex_groups": len(obj.vertex_groups),
        "unweighted_vertices": unweighted,
        "over_4_influences": over_limit,
        "weights_not_normalized": bad_sum,
        "armature_modifier": "ARMATURE" in modifiers,
    }


def world_bounds(objects) -> tuple[list[float], list[float]]:
    from mathutils import Vector

    lo = [math.inf] * 3
    hi = [-math.inf] * 3
    for obj in objects:
        for corner in obj.bound_box:
            v = obj.matrix_world @ Vector(corner)
            for i in range(3):
                lo[i] = min(lo[i], v[i])
                hi[i] = max(hi[i], v[i])
    return lo, hi


def validate(args: argparse.Namespace) -> dict:
    started = time.time()
    load(args.input)
    report = Report()

    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    # the glTF importer adds an icosphere as a bone custom shape; it is not asset geometry
    helper_meshes = {
        pb.custom_shape
        for arm in armatures
        for pb in arm.pose.bones
        if pb.custom_shape is not None
    }
    meshes = [
        o for o in bpy.data.objects if o.type == "MESH" and o not in helper_meshes
    ]

    if not meshes:
        report.error("mesh.present", "no mesh objects in the file")
        return _finish(args, report, {}, started)

    report.ok("mesh.present", f"{len(meshes)} mesh object(s)")

    aggregate = {k: 0 for k in (
        "vertices", "edges", "polygons", "quads", "tris", "ngons", "triangle_faces",
        "nonmanifold_edges", "boundary_edges", "degenerate_faces", "loose_vertices",
        "split_vertices", "islands", "uv_outside_loops", "uv_zero_area_faces",
    )}
    uv_layers: list[str] = []
    signed_volume = 0.0
    finite = True
    per_mesh = {}

    for obj in meshes:
        stats = mesh_stats(obj)
        per_mesh[obj.name] = {k: stats[k] for k in (
            "vertices", "polygons", "triangle_faces", "nonmanifold_edges",
            "boundary_edges", "islands",
        )}
        for key in aggregate:
            aggregate[key] += stats[key]
        uv_layers.extend(stats["uv_layers"])
        signed_volume += stats["signed_volume"]
        finite = finite and stats["finite"]

    names = ", ".join(f"{m.name} ({len(m.data.polygons)}p)" for m in meshes)

    # -- geometry ---------------------------------------------------------- #
    if not finite:
        report.error("geometry.finite", "mesh contains NaN or infinite coordinates")
    if aggregate["degenerate_faces"]:
        report.error("geometry.degenerate", f"{aggregate['degenerate_faces']} zero-area faces")
    elif aggregate["polygons"]:
        report.ok("geometry.degenerate", "no zero-area faces")

    if aggregate["nonmanifold_edges"]:
        message = f"{aggregate['nonmanifold_edges']} non-manifold edges"
        (report.error if args.require_manifold else report.warn)("geometry.manifold", message)
    else:
        report.ok("geometry.manifold", "manifold edges")

    if aggregate["boundary_edges"]:
        report.warn("geometry.closed", f"{aggregate['boundary_edges']} boundary edges (open surface)")
    else:
        report.ok("geometry.closed", "watertight")

    if aggregate["loose_vertices"]:
        report.warn("geometry.loose", f"{aggregate['loose_vertices']} loose vertices")
    report.ok(
        "geometry.welded",
        f"topology evaluated on welded mesh; {aggregate['split_vertices']} split "
        "vertices from UV/normal seams",
    )

    if aggregate["islands"] > args.max_parts:
        report.warn("geometry.islands", f"{aggregate['islands']} mesh islands (max {args.max_parts})")
    else:
        report.ok("geometry.islands", f"{aggregate['islands']} mesh island(s)")

    if signed_volume < 0:
        report.warn("geometry.normals", "negative signed volume — normals may be flipped")
    else:
        report.ok("geometry.normals", "normals point outward")

    if aggregate["triangle_faces"] > args.max_tris:
        report.error(
            "budget.tris",
            f"{aggregate['triangle_faces']} triangles exceeds {args.max_tris}",
        )
    else:
        report.ok("budget.tris", f"{aggregate['triangle_faces']} triangles (max {args.max_tris})")

    quad_ratio = aggregate["quads"] / max(aggregate["polygons"], 1)
    if aggregate["quads"]:
        if quad_ratio < 0.5 and args.expect_quads:
            report.warn(
                "topology.quads",
                f"{quad_ratio:.0%} quads — poor input for rigging (run scripts/remesh.py)",
            )
        else:
            report.ok("topology.quads", f"{quad_ratio:.0%} quads")
    elif args.expect_quads:
        report.warn(
            "topology.quads",
            "file has no quads — glTF triangulates on export; remesh before export "
            "if you need quad topology for rigging",
        )
    else:
        report.ok("topology.quads", "triangulated file (quad ratio is lost on glTF export)")

    # -- UV ---------------------------------------------------------------- #
    if not uv_layers:
        (report.error if args.require_uv else report.warn)(
            "uv.present", "no UV layer — texturing and lightmaps are impossible"
        )
    else:
        report.ok("uv.present", f"UV layers: {', '.join(sorted(set(uv_layers)))}")
        if aggregate["uv_outside_loops"]:
            report.warn(
                "uv.bounds",
                f"{aggregate['uv_outside_loops']} UV loops outside 0..1",
            )
        else:
            report.ok("uv.bounds", "UVs inside 0..1")
        if aggregate["uv_zero_area_faces"]:
            report.error(
                "uv.degenerate", f"{aggregate['uv_zero_area_faces']} faces with zero UV area"
            )

    # -- materials and textures -------------------------------------------- #
    materials = {slot.material for obj in meshes for slot in obj.material_slots if slot.material}
    if not materials:
        report.warn("materials.present", "no materials assigned")
    elif len(materials) > args.max_materials:
        report.warn("materials.count", f"{len(materials)} materials (max {args.max_materials})")
    else:
        report.ok("materials.count", f"{len(materials)} material(s)")

    images = [img for img in bpy.data.images if img.source == "FILE"]
    missing = []
    for img in images:
        if img.packed_file is None and not Path(bpy.path.abspath(img.filepath)).is_file():
            missing.append(img.name)
    if missing:
        report.error("textures.missing", "missing files: " + ", ".join(missing))
    oversized = [img.name for img in images if max(img.size) > args.max_texture]
    if oversized:
        report.warn("textures.size", f"larger than {args.max_texture}px: {', '.join(oversized)}")

    # -- transform ---------------------------------------------------------- #
    lo, hi = world_bounds(meshes)
    size = [hi[i] - lo[i] for i in range(3)]
    height = size[2]
    report.ok("size.dimensions", f"{size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} m")

    if height <= 0 or height < 0.01 or height > 50:
        report.warn("size.units", f"height {height:.3f} m looks wrong; check units")
    if args.target_height:
        scale = args.target_height / height if height > 0 else 0
        if abs(scale - 1) > 0.01:
            report.warn(
                "size.target",
                f"to reach {args.target_height} m multiply by {scale:.3f}",
            )
        else:
            report.ok("size.target", f"matches {args.target_height} m")

    unsquashed = [o.name for o in meshes if any(abs(s - 1) > 1e-3 for s in o.scale)]
    if unsquashed:
        report.warn("transform.scale", "unapplied object scale: " + ", ".join(unsquashed))

    if not args.no_origin_check and height > 0:
        tol = max(height * 0.02, 0.01)
        origin_errors = []
        for obj in meshes:
            pos = obj.matrix_world.translation
            if abs(pos.z - lo[2]) > tol:
                origin_errors.append(f"{obj.name}: z={pos.z - lo[2]:+.3f} from base")
            if abs(pos.x - (lo[0] + hi[0]) / 2) > max(size[0] * 0.5, 0.01) or \
               abs(pos.y - (lo[1] + hi[1]) / 2) > max(size[1] * 0.5, 0.01):
                origin_errors.append(f"{obj.name}: origin not centred in XY")
        if origin_errors:
            report.warn("transform.origin", "; ".join(origin_errors))
        else:
            report.ok("transform.origin", "origin at base centre")

    # -- rigging ------------------------------------------------------------ #
    if armatures:
        bones = sum(len(a.data.bones) for a in armatures)
        report.ok("rig.armature", f"{len(armatures)} armature(s), {bones} bones")
        for obj in meshes:
            stats = skin_stats(obj)
            if stats is None:
                report.warn(
                    "rig.skin",
                    f"{obj.name}: no vertex groups (static part or unskinned mesh)",
                )
                continue
            if not stats["armature_modifier"]:
                report.error("rig.modifier", f"{obj.name}: vertex groups but no armature modifier")
            if stats["unweighted_vertices"]:
                report.error(
                    "rig.weights",
                    f"{obj.name}: {stats['unweighted_vertices']} unweighted vertices",
                )
            else:
                report.ok("rig.weights", f"{obj.name}: every vertex is weighted")
            if stats["over_4_influences"]:
                report.warn(
                    "rig.influences",
                    f"{obj.name}: {stats['over_4_influences']} vertices with >4 influences",
                )
            if stats["weights_not_normalized"]:
                report.warn(
                    "rig.normalized",
                    f"{obj.name}: {stats['weights_not_normalized']} vertices with weight sum != 1",
                )
    else:
        report.ok("rig.armature", "no armature (static asset)")

    if bpy.data.actions:
        report.ok("animations", f"{len(bpy.data.actions)} action(s)")

    # -- scene hygiene ------------------------------------------------------ #
    extras = [o.name for o in bpy.data.objects if o.type not in ("MESH", "ARMATURE")]
    if extras:
        report.warn("scene.extras", "extra objects: " + ", ".join(extras))

    return _finish(args, report, {
        "objects": names,
        "per_mesh": per_mesh,
        "aggregate": aggregate,
        "materials": len(materials),
        "images": [
            {"name": img.name, "size": list(img.size), "packed": img.packed_file is not None}
            for img in images
        ],
        "dimensions": [round(v, 4) for v in size],
        "height": round(height, 4),
        "armatures": len(armatures),
        "actions": len(bpy.data.actions),
    }, started)


def lookup_fix(check_id: str) -> tuple[str, str | None, str]:
    if check_id in CHECK_FIX:
        return CHECK_FIX[check_id]
    prefix = check_id.split(".", 1)[0]
    for key, value in CHECK_FIX.items():
        if key.startswith(prefix + "."):
            return value
    return ("manual", None, "no automatic fix known")


def _finish(args: argparse.Namespace, report: Report, stats: dict, started: float) -> dict:
    errors = report.count("error")
    warnings = report.count("warn")
    ok = errors == 0 and not (args.strict and warnings > 0)

    # annotate every failing check with its fix; build the ordered auto plan
    steps: dict[str, list[str]] = {}
    for check in report.checks:
        if check["status"] == "ok":
            check["fix"] = None
            check["fix_mode"] = None
            continue
        mode, step, action = lookup_fix(check["id"])
        check["fix_mode"] = mode
        check["fix"] = action
        if mode == "auto" and step:
            steps.setdefault(step, []).append(check["id"])
    fix_plan = [{"step": s, "checks": steps[s]} for s in STEP_ORDER if s in steps]

    result = {
        "file": str(Path(args.input).resolve()),
        "ok": ok,
        "errors": errors,
        "warnings": warnings,
        "seconds": round(time.time() - started, 2),
        "fix_plan": fix_plan,
        "summary": {
            "auto_fixable": sum(1 for c in report.checks if c.get("fix_mode") == "auto"),
            "manual": sum(1 for c in report.checks if c.get("fix_mode") == "manual"),
            "fatal": sum(1 for c in report.checks if c.get("fix_mode") == "fatal"),
        },
        "stats": stats,
        "checks": report.checks,
    }

    if not args.quiet:
        print(f"\n{'PASS' if ok else 'FAIL'} {args.input}")
        for check in report.checks:
            if check["status"] != "ok":
                print(f"  [{check['status']}] {check['id']}: {check['message']}")
        if stats:
            print(f"  geometry: {stats['aggregate']['triangle_faces']} tris, "
                  f"{stats['aggregate']['quads']} quads, "
                  f"{stats['aggregate']['islands']} island(s), "
                  f"{stats['aggregate']['boundary_edges']} boundary edges")
            print(f"  size: {' x '.join(f'{v:.2f}' for v in stats['dimensions'])} m")

    if args.json_path:
        Path(args.json_path).write_text(
            json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    print("VALIDATION_RESULT " + json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    args = parse_args()
    try:
        result = validate(args)
    except Exception as exc:  # noqa: BLE001 - report, do not traceback into Blender
        print(f"VALIDATION_ERROR {type(exc).__name__}: {exc}")
        raise SystemExit(2)
    raise SystemExit(0 if result["ok"] else 1)