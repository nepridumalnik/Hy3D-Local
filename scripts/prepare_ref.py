"""Prepare a reference image for Hunyuan3D-2 mini: rembg -> crop -> pad to 518x518 on black."""
import sys
from PIL import Image
from rembg import remove, new_session

src, dst = sys.argv[1], sys.argv[2]
SIZE = 518
MARGIN = 0.08  # fraction of object size kept around the crop

img = Image.open(src).convert("RGB")
session = new_session("u2net")
cut = remove(img, session=session)  # RGBA

alpha = cut.getchannel("A")
bbox = alpha.getbbox()
if bbox is None:
    raise SystemExit("rembg found no foreground")
l, t, r, b = bbox
w, h = r - l, b - t
pad = int(max(w, h) * MARGIN)
l, t = max(0, l - pad), max(0, t - pad)
r, b = min(cut.width, r + pad), min(cut.height, b + pad)
cut = cut.crop((l, t, r, b))

# pad to square on black, then resize to 518
side = max(cut.size)
canvas = Image.new("RGBA", (side, side), (0, 0, 0, 255))
canvas.paste(cut, ((side - cut.width) // 2, (side - cut.height) // 2), cut)
canvas = canvas.resize((SIZE, SIZE), Image.LANCZOS)

out = Image.new("RGB", (SIZE, SIZE), (0, 0, 0))
out.paste(canvas, (0, 0), canvas)
out.save(dst)
print(f"saved {dst} ({SIZE}x{SIZE}, object bbox {bbox})")