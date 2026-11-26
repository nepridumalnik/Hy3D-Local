"""Project reference photos onto a mesh and bake a UV texture in Blender.

Views: the reference at its capture angle + a horizontally mirrored copy at the
mirrored azimuth. Uncovered texels are filled by color diffusion in UV space.
Exports a textured GLB and a texture PNG.

Usage: blender --background --python texture_project.py -- <glb> <ref_png> <out_prefix> <azimuth_deg>
"""
import bpy
import math
import sys
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

args = sys.argv[sys.argv.index("--") + 1:]
GLB, REF, OUT, AZ = args[0], args[1], args[2], float(args[3])
EL = 18.0
TEX = 1024
REF_SIZE = 518
FIT = 0.86  # object bbox fraction of the reference frame (matches prepare_ref margin)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)
obj = next(o for o in bpy.data.objects if o.type == "MESH")
bpy.context.view_layer.objects.active = obj
obj.select_set(True)

# UV unwrap
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.001)
bpy.ops.object.mode_set(mode="OBJECT")

me = obj.data
mw = obj.matrix_world
verts = np.array([(mw @ v.co)[:] for v in me.vertices])
faces = np.array([p.vertices[:] for p in me.polygons])
loops_uv = me.uv_layers.active.data
face_uvs = np.array([[loops_uv[li].uv[:] for li in p.loop_indices] for p in me.polygons])

center = (verts.min(0) + verts.max(0)) / 2
bvh = BVHTree.FromPolygons(verts.tolist(), faces.tolist())
print(f"UV range: {face_uvs.min():.3f}..{face_uvs.max():.3f}")
uv_area = 0.5 * np.abs(
    (face_uvs[:, 1, 0] - face_uvs[:, 0, 0]) * (face_uvs[:, 2, 1] - face_uvs[:, 0, 1])
    - (face_uvs[:, 2, 0] - face_uvs[:, 0, 0]) * (face_uvs[:, 1, 1] - face_uvs[:, 0, 1])
).sum()
print(f"total UV triangle area: {uv_area:.3f} (1.0 = full square)")

ref_img = bpy.data.images.load(REF)
ref = np.array(ref_img.pixels[:]).reshape(REF_SIZE, REF_SIZE, 4)[::-1, :, :3]  # flip to top-down
ref_mirror = ref[:, ::-1, :]

acc_c = np.zeros((TEX, TEX, 3))
acc_w = np.zeros((TEX, TEX))
face_cov = np.zeros(len(faces), dtype=bool)
face_col = np.zeros((len(faces), 3))


def raster_face(fi, col, w, vcols=None):
    uv = face_uvs[fi] * TEX
    x0, x1 = int(max(0, np.floor(uv[:, 0].min()))), int(min(TEX - 1, np.ceil(uv[:, 0].max())))
    y0, y1 = int(max(0, np.floor(uv[:, 1].min()))), int(min(TEX - 1, np.ceil(uv[:, 1].max())))
    if x1 < x0 or y1 < y0:
        return
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    d0 = (uv[1, 1] - uv[2, 1]) * (uv[0, 0] - uv[2, 0]) + (uv[2, 0] - uv[1, 0]) * (uv[0, 1] - uv[2, 1])
    if abs(d0) < 1e-9:
        return
    w0 = ((uv[1, 1] - uv[2, 1]) * (gx - uv[2, 0]) + (uv[2, 0] - uv[1, 0]) * (gy - uv[2, 1])) / d0
    w1 = ((uv[2, 1] - uv[0, 1]) * (gx - uv[2, 0]) + (uv[0, 0] - uv[2, 0]) * (gy - uv[2, 1])) / d0
    w2 = 1 - w0 - w1
    inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
    if not inside.any():
        return
    if vcols is not None:
        pix = (w0[inside, None] * vcols[0] + w1[inside, None] * vcols[1]
               + w2[inside, None] * vcols[2])
    else:
        pix = np.tile(col, (inside.sum(), 1))
    acc_c[y0:y1 + 1, x0:x1 + 1][inside] += pix * w
    acc_w[y0:y1 + 1, x0:x1 + 1][inside] += w


def project_view(az_deg, image, weight):
    az, el = math.radians(az_deg), math.radians(EL)
    c = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    fwd = -c
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    upv = np.cross(right, fwd)
    rel = verts - center
    xs, ys = rel @ right, rel @ upv
    s = FIT * REF_SIZE / max(xs.max() - xs.min(), ys.max() - ys.min())
    cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
    px = (xs - cx) * s + REF_SIZE / 2
    py = REF_SIZE / 2 - (ys - cy) * s

    origin_base = center + c * 10.0
    splat = np.zeros((REF_SIZE, REF_SIZE, 3))
    # erode object mask: skip silhouette-adjacent samples (dark shadow bleed)
    er = image.sum(axis=2) > 0.15
    for _ in range(5):
        er = er & np.roll(er, 1, 0) & np.roll(er, -1, 0) & np.roll(er, 1, 1) & np.roll(er, -1, 1)
    # per-vertex samples for smooth interpolation inside UV triangles
    vu = np.clip(px.astype(int), 0, REF_SIZE - 1)
    vv = np.clip(py.astype(int), 0, REF_SIZE - 1)
    vcol = image[vv, vu]
    vvalid = er[vv, vu]
    dbg = {"facing": 0, "ray": 0, "black": 0, "uv": 0}
    for fi in range(len(faces)):
        a, b, d = faces[fi]
        n = np.cross(verts[b] - verts[a], verts[d] - verts[a])
        nl = np.linalg.norm(n)
        if nl < 1e-12:
            continue
        n /= nl
        facing = abs(float(np.dot(n, c)))  # winding may be flipped; ray test decides visibility
        if facing < 0.15:
            continue
        dbg["facing"] += 1
        fc = verts[faces[fi]].mean(0)
        origin = Vector(origin_base)
        direction = Vector(fc - origin_base)
        dist = direction.length
        direction.normalize()
        hit = bvh.ray_cast(origin, direction, dist + 1e-3)
        if hit[0] is None or hit[2] != fi:
            continue
        dbg["ray"] += 1
        u = int(np.clip(px[faces[fi]].mean(), 0, REF_SIZE - 1))
        v = int(np.clip(py[faces[fi]].mean(), 0, REF_SIZE - 1))
        col = image[v, u]
        if not er[v, u]:  # background or silhouette edge
            continue
        dbg["black"] += 1
        splat[v, u] = col
        va, vb, vd = faces[fi]
        smooth = vvalid[va] and vvalid[vb] and vvalid[vd]
        w = weight * facing ** 2
        vcols = (vcol[va], vcol[vb], vcol[vd]) if smooth else None
        face_cov[fi] = True
        face_col[fi] = (vcol[va] + vcol[vb] + vcol[vd]) / 3 if smooth else col
        raster_face(fi, col, w, vcols=vcols)
        dbg["uv"] += 1
    print(f"view az={az_deg}: covered {100 * (acc_w > 0).mean():.1f}% of texels | stages {dbg} of {len(faces)}")
    if abs(az_deg - AZ) < 1e-6:
        dbg_img = bpy.data.images.new("Splat", REF_SIZE, REF_SIZE, alpha=False)
        dbg_img.pixels = np.concatenate([splat[::-1], np.ones((REF_SIZE, REF_SIZE, 1))], axis=2).ravel().tolist()
        dbg_img.filepath_raw = f"{OUT}_splat.png"
        dbg_img.file_format = "PNG"
        dbg_img.save()


project_view(AZ, ref, 1.0)
project_view(180 - AZ, ref_mirror, 1.0)

# transfer color to uncovered faces from nearest covered face in 3D
# (bands and wood continue around corners instead of UV-space smear)
from mathutils.kdtree import KDTree
kd = KDTree(int(face_cov.sum()))
for fi in np.where(face_cov)[0]:
    kd.insert(Vector(verts[faces[fi]].mean(0)), int(fi))
kd.balance()
for fi in np.where(~face_cov)[0]:
    _, idx, _ = kd.find(Vector(verts[faces[fi]].mean(0)))
    raster_face(int(fi), face_col[idx], 1.0)
print(f"3D transfer filled {(~face_cov).sum()} uncovered faces")

# fill uncovered texels: coarse-scale diffusion (reaches whole islands), then refine
tex = np.zeros((TEX, TEX, 3))
known = acc_w > 0
tex[known] = acc_c[known] / acc_w[known, None]
# drop shadow-dark seeds so hidden sides fill from lit wood/brass, not shadows
dark = known & (tex.mean(axis=2) < 0.10)
known &= ~dark
S = 8
small_tex = tex.reshape(TEX // S, S, TEX // S, S, 3).mean(axis=(1, 3))
small_known = known.reshape(TEX // S, S, TEX // S, S).mean(axis=(1, 3)) > 0.05
sm = ~small_known
for _ in range(800):
    if not sm.any():
        break
    nbr = (np.roll(small_tex, 1, 0) + np.roll(small_tex, -1, 0)
           + np.roll(small_tex, 1, 1) + np.roll(small_tex, -1, 1)) / 4
    small_tex[sm] = nbr[sm]
up = np.repeat(np.repeat(small_tex, S, axis=0), S, axis=1)
mask = ~known
tex[mask] = up[mask]
for _ in range(60):
    nbr = (np.roll(tex, 1, 0) + np.roll(tex, -1, 0) + np.roll(tex, 1, 1) + np.roll(tex, -1, 1)) / 4
    tex[mask] = nbr[mask]
print(f"final coverage before fill: {100 * known.mean():.1f}%")

# save texture PNG (Blender pixels are bottom-up)
out_img = bpy.data.images.new("BakedTexture", TEX, TEX, alpha=False)
rgba = np.concatenate([tex[::-1], np.ones((TEX, TEX, 1))], axis=2)
out_img.pixels = rgba.ravel().tolist()
out_img.filepath_raw = f"{OUT}_texture.png"
out_img.file_format = "PNG"
out_img.save()

# material + export
mat = bpy.data.materials.new("ProjectedRef")
mat.use_nodes = True
nt = mat.node_tree
bsdf = nt.nodes["Principled BSDF"]
bsdf.inputs["Roughness"].default_value = 0.6
tex_node = nt.nodes.new("ShaderNodeTexImage")
tex_node.image = out_img
nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
me.materials.clear()
me.materials.append(mat)

bpy.ops.export_scene.gltf(filepath=f"{OUT}_textured.glb", export_format="GLB", use_selection=True)
print(f"saved {OUT}_textured.glb and {OUT}_texture.png")