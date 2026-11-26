"""Hy3D Prep — ComfyUI custom node pack."""

from .src.nodes import Hy3DPrepareImage, Hy3DPromptTranslate

NODE_CLASS_MAPPINGS = {
    "Hy3DPrepareImage": Hy3DPrepareImage,
    "Hy3DPromptTranslate": Hy3DPromptTranslate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Hy3DPrepareImage": "Hy3D Prepare Image (rembg + 518)",
    "Hy3DPromptTranslate": "Hy3D Prompt Translate (RU->EN)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]