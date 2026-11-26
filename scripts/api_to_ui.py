"""Convert an API-format ComfyUI workflow to UI (canvas) format.

Usage: python api_to_ui.py <api.json> <ui.json> [--server http://127.0.0.1:8188]
Adds a muted LoadImage wired to Hy3DPrepareImage.override_image so the user
can unmute it to run from their own picture.
"""
import json
import sys
import urllib.request

api_path, ui_path = sys.argv[1], sys.argv[2]
server = sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == "--server" else "http://127.0.0.1:8188"

api = json.load(open(api_path))
info = json.load(urllib.request.urlopen(f"{server}/object_info"))


def is_link(v):
    return isinstance(v, list) and len(v) == 2 and isinstance(v[1], int)


def widget_names(ntype):
    order = info[ntype].get("input_order", {})
    names = list(order.get("required", [])) + list(order.get("optional", []))
    req = info[ntype]["input"].get("required", {})
    opt = info[ntype]["input"].get("optional", {})
    out = []
    for n in names:
        spec = req.get(n) or opt.get(n)
        if spec is None:
            continue
        t = spec[0]
        if isinstance(t, list) or t in ("INT", "FLOAT", "STRING", "BOOLEAN"):
            out.append(n)
    return out


def default_of(ntype, name):
    for section in ("required", "optional"):
        spec = info[ntype]["input"].get(section, {}).get(name)
        if spec and len(spec) > 1 and isinstance(spec[1], dict) and "default" in spec[1]:
            return spec[1]["default"]
    return None


links = []          # [id, from, from_slot, to, to_slot, type]
node_inputs = {}    # id -> [{name, type, link}]
node_outputs = {}   # id -> [{name, type, links, slot_index}]
widgets = {}        # id -> values
next_link = 1

# topological order
ids = list(api.keys())
depth = {}
def get_depth(i):
    if i in depth:
        return depth[i]
    d = 0
    for v in api[i]["inputs"].values():
        if is_link(v):
            d = max(d, get_depth(str(v[0])) + 1)
    depth[i] = d
    return d
for i in ids:
    get_depth(i)
order = sorted(ids, key=lambda i: (depth[i], int(i)))

# pre-create outputs/inputs for every node (links may point forward)
for i in ids:
    ntype = api[i]["class_type"]
    node_outputs[i] = [
        {"name": n, "type": t, "links": [], "slot_index": s}
        for s, (n, t) in enumerate(zip(info[ntype]["output_name"], info[ntype]["output"]))
    ]
    node_inputs[i] = []

for i in ids:
    ntype = api[i]["class_type"]
    wvals = []
    wnames = widget_names(ntype)
    api_in = api[i]["inputs"]
    # link inputs first (in object_info order)
    all_order = list(info[ntype].get("input_order", {}).get("required", [])) + \
                list(info[ntype].get("input_order", {}).get("optional", []))
    for name in all_order:
        if name in api_in and is_link(api_in[name]):
            src, slot = str(api_in[name][0]), api_in[name][1]
            t = info[ntype]["input"].get("required", {}).get(name) or info[ntype]["input"].get("optional", {}).get(name)
            tname = t[0].split(",")[0] if isinstance(t[0], str) else t[0][0]
            lid = next_link; next_link += 1
            links.append([lid, int(src), slot, int(i), len(node_inputs[i]), tname])
            node_inputs[i].append({"name": name, "type": tname, "link": lid})
            node_outputs[src][slot]["links"].append(lid)
    for name in wnames:
        if name in api_in and is_link(api_in[name]):
            continue
        val = api_in.get(name, default_of(ntype, name))
        wvals.append(val)
        if name == "seed":
            wvals.append("randomize" if ntype == "KSampler" else "fixed")
    widgets[i] = wvals

# muted LoadImage -> override_image on the prep node
prep = next((i for i in ids if api[i]["class_type"] == "Hy3DPrepareImage"), None)
if prep:
    lid = next_link; next_link += 1
    load_id = max(int(i) for i in ids) + 1
    api[str(load_id)] = {"class_type": "LoadImage", "inputs": {"image": "hy3d_chest_518.png", "upload": "image"}}
    ids.append(str(load_id))
    order.append(str(load_id))
    depth[str(load_id)] = 0
    node_outputs[str(load_id)] = [
        {"name": "IMAGE", "type": "IMAGE", "links": [lid], "slot_index": 0},
        {"name": "MASK", "type": "MASK", "links": [], "slot_index": 1},
    ]
    node_inputs[str(load_id)] = []
    widgets[str(load_id)] = ["hy3d_chest_518.png", "image"]
    links.append([lid, load_id, 0, int(prep), len(node_inputs[prep]), "IMAGE"])
    node_inputs[prep].append({"name": "override_image", "type": "IMAGE", "link": lid})

# layout
by_depth = {}
for i in order:
    by_depth.setdefault(depth[i], []).append(i)
pos = {}
for d, group in by_depth.items():
    for k, i in enumerate(group):
        pos[i] = [80 + d * 400, 80 + k * 300]

nodes = []
TITLES = {
    "CheckpointLoaderSimple": "1 · Checkpoint (SDXL)",
    "Hy3DPromptTranslate": None,  # set per-node below
    "CLIPTextEncode": None,  # set per-node below
    "EmptyLatentImage": "4 · Latent 1024x1024",
    "KSampler": "5 · Sampler (6 steps)",
    "VAEDecode": "6 · VAE Decode",
    "LoadImage": "7 · YOUR image (Ctrl+M to unmute)",
    "Hy3DPrepareImage": "8 · Prep: rembg + 518",
    "Hy3DModelLoader": "9 · Hunyuan3D model",
    "Hy3DGenerateMesh": "10 · Mesh diffusion (30 steps)",
    "Hy3DVAEDecode": "11 · Mesh decode",
    "Hy3DPostprocessMesh": "12 · Cleanup + 40k faces",
    "Hy3DExportMesh": "13 · Export GLB",
    "Preview3D": "14 · 3D PREVIEW (interactive)",
    "SaveImage": "15 · Save reference PNG",
}
for idx, i in enumerate(order):
    ntype = api[i]["class_type"]
    mode = 2 if ntype == "LoadImage" else 0
    title = TITLES.get(ntype)
    if ntype == "CLIPTextEncode":
        title = "CLIP encode (auto)"
    if ntype == "Hy3DPromptTranslate":
        title = "2 · ПРОМПТ (RU/EN)" if i == "16" else "3 · НЕГАТИВ (RU/EN)"
    node = {
        "id": int(i),
        "type": ntype,
        "pos": pos[i],
        "size": [340, 220],
        "flags": {},
        "order": idx,
        "mode": mode,
        "inputs": node_inputs[i],
        "outputs": node_outputs[i],
        "properties": {"Node name for S&R": ntype},
        "widgets_values": widgets[i],
    }
    if title:
        node["title"] = title
    nodes.append(node)

ui = {
    "last_node_id": max(int(i) for i in ids),
    "last_link_id": next_link - 1,
    "nodes": nodes,
    "links": links,
    "groups": [],
    "config": {},
    "extra": {},
    "version": 0.4,
}
json.dump(ui, open(ui_path, "w"), indent=1, ensure_ascii=False)
print(f"saved {ui_path}: {len(nodes)} nodes, {len(links)} links")