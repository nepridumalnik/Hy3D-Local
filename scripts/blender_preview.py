"""Render preview views of a GLB in Blender (headless)."""
import bpy
import math
import sys
from mathutils import Vector

GLB = sys.argv[-2]
OUT = sys.argv[-1]
SIZE = 800

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)

meshes = [o for o in bpy.data.objects if o.type == "MESH"]
mins = [min((o.matrix_world @ Vector(c))[i] for o in meshes for c in o.bound_box) for i in range(3)]
maxs = [max((o.matrix_world @ Vector(c))[i] for o in meshes for c in o.bound_box) for i in range(3)]
center = Vector(((mins[i] + maxs[i]) / 2 for i in range(3)))
extent = max(maxs[i] - mins[i] for i in range(3))

# neutral material for untextured preview (skip with --keepmat)
if "--keepmat" not in sys.argv:
    mat = bpy.data.materials.new("PreviewMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.38, 0.34, 0.29, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
    for o in meshes:
        o.data.materials.clear()
        o.data.materials.append(mat)

target = bpy.data.objects.new("Target", None)
target.location = center
bpy.context.collection.objects.link(target)

world = bpy.data.worlds.new("World")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.88, 0.88, 0.90, 1.0)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.25
bpy.context.scene.world = world

key = bpy.data.lights.new("Key", "SUN")
key.energy = 4.0
key.angle = math.radians(15)
key_obj = bpy.data.objects.new("Key", key)
key_obj.rotation_euler = (math.radians(50), math.radians(-15), math.radians(35))
bpy.context.collection.objects.link(key_obj)

fill = bpy.data.lights.new("Fill", "AREA")
fill.energy = 60.0
fill.size = 6.0
fill_obj = bpy.data.objects.new("Fill", fill)
fill_obj.location = center + Vector((-4, -3, 2))
fill_obj.rotation_euler = (math.radians(60), 0, math.radians(-125))
bpy.context.collection.objects.link(fill_obj)

cam_data = bpy.data.cameras.new("Camera")
cam_data.lens = 55
cam = bpy.data.objects.new("Camera", cam_data)
bpy.context.collection.objects.link(cam)
bpy.context.scene.camera = cam
con = cam.constraints.new("TRACK_TO")
con.target = target
con.track_axis = "TRACK_NEGATIVE_Z"
con.up_axis = "UP_Y"

scene = bpy.context.scene
for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
    try:
        scene.render.engine = engine
        break
    except TypeError:
        continue
if scene.render.engine == "CYCLES":
    scene.cycles.samples = 32
scene.render.resolution_x = SIZE
scene.render.resolution_y = SIZE
scene.render.film_transparent = False
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"

dist = extent * 2.6
views = [("front", 55, 18), ("side", 145, 12), ("back", 235, 18)]

if OUT.endswith(".blend"):
    # save a ready-to-open project: camera on the front view, viewport in camera view
    azr, elr = math.radians(55), math.radians(18)
    cam.location = center + Vector((
        dist * math.cos(elr) * math.cos(azr),
        dist * math.cos(elr) * math.sin(azr),
        dist * math.sin(elr),
    ))
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
                area.spaces.active.shading.type = "MATERIAL"
    bpy.ops.wm.save_as_mainfile(filepath=OUT)
    print(f"saved project {OUT}")
    sys.exit(0)

for name, az, el in views:
    azr, elr = math.radians(az), math.radians(el)
    cam.location = center + Vector((
        dist * math.cos(elr) * math.cos(azr),
        dist * math.cos(elr) * math.sin(azr),
        dist * math.sin(elr),
    ))
    scene.render.filepath = f"{OUT}_{name}.png"
    bpy.ops.render.render(write_still=True)
    print(f"rendered {name} with {scene.render.engine}")