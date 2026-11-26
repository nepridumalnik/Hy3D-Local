"""Hy3D Prep — reference image preparation for Hunyuan3D-2.

Takes a generated or uploaded image, removes the background (rembg/u2net),
crops to the subject, pads to a square and resizes to 518x518 on black —
exactly what the Hunyuan3D DINOv2 conditioner expects.
"""

import numpy as np
import torch
from PIL import Image

_SESSION = None


def _rembg_session():
    global _SESSION
    if _SESSION is None:
        from rembg import new_session
        _SESSION = new_session("u2net")
    return _SESSION


class Hy3DPrepareImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Generated image (e.g. from VAEDecode)."}),
                "size": ("INT", {"default": 518, "min": 256, "max": 1024, "step": 2}),
                "margin": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.4, "step": 0.01}),
            },
            "optional": {
                "override_image": ("IMAGE", {"tooltip": "Connect a LoadImage here to use your own picture instead of the generated one. Mute the LoadImage to fall back to the generated image."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "prepare"
    CATEGORY = "Hunyuan3DWrapper"

    def prepare(self, image, size=518, margin=0.08, override_image=None):
        from rembg import remove

        src = override_image if override_image is not None else image
        if src is None:
            raise ValueError("Hy3DPrepareImage: no image — connect a generated image or unmute the LoadImage override")
        arr = (src[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        pil = Image.fromarray(arr).convert("RGB")
        cut = remove(pil, session=_rembg_session())

        bbox = cut.getchannel("A").getbbox()
        if bbox is None:
            raise ValueError("Hy3DPrepareImage: background removal found no foreground")
        l, t, r, b = bbox
        pad = int(max(r - l, b - t) * margin)
        l, t = max(0, l - pad), max(0, t - pad)
        r, b = min(cut.width, r + pad), min(cut.height, b + pad)
        cut = cut.crop((l, t, r, b))

        side = max(cut.size)
        canvas = Image.new("RGBA", (side, side), (0, 0, 0, 255))
        canvas.paste(cut, ((side - cut.width) // 2, (side - cut.height) // 2), cut)
        canvas = canvas.resize((size, size), Image.LANCZOS)

        out = Image.new("RGB", (size, size), (0, 0, 0))
        out.paste(canvas, (0, 0), canvas)
        tensor = torch.from_numpy(np.asarray(out).astype(np.float32) / 255.0).unsqueeze(0)
        return (tensor,)


_TRANSLATOR = None


class Hy3DPromptTranslate:
    """Pass-through for English prompts; ru->en translation (MarianMT) otherwise."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": ""}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "translate"
    CATEGORY = "Hunyuan3DWrapper"

    def translate(self, text):
        import re
        if not re.search(r"[А-Яа-яЁё]", text):
            return (text,)

        global _TRANSLATOR
        if _TRANSLATOR is None:
            from transformers import MarianMTModel, MarianTokenizer
            name = "Helsinki-NLP/opus-mt-ru-en"
            tok = MarianTokenizer.from_pretrained(name)
            mod = MarianMTModel.from_pretrained(name)
            mod.eval()
            _TRANSLATOR = (tok, mod)
        tok, mod = _TRANSLATOR

        ids = tok([text], return_tensors="pt", padding=True)
        with torch.no_grad():
            out = mod.generate(**ids, max_new_tokens=200, num_beams=4)
        english = tok.batch_decode(out, skip_special_tokens=True)[0]
        for bad, good in (
            ("science fantastic", "sci-fi"),
            ("water sign", "watermark"),
            ("single-ton background", "solid background"),
            ("conceptual art game asset", "game asset concept art"),
        ):
            english = english.replace(bad, good)
        print(f"[Hy3D] RU->EN: {english}")
        return (english,)


NODE_CLASS_MAPPINGS = {
    "Hy3DPrepareImage": Hy3DPrepareImage,
    "Hy3DPromptTranslate": Hy3DPromptTranslate,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Hy3DPrepareImage": "Hy3D Prepare Image (rembg + 518)",
    "Hy3DPromptTranslate": "Hy3D Prompt Translate (RU->EN)",
}