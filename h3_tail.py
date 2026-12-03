import os
from uuid import uuid4

import folder_paths
import node_helpers
from safetensors.torch import load, save_file

from .lib import download_bytes


VIDEO_STEPS = 7
AUDIO_STEPS = 37


class FantasioSaveH3Tail:
    CATEGORY = "Fantasio/video"
    FUNCTION = "save"
    OUTPUT_NODE = True
    RETURN_TYPES = ()

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent": ("LATENT",), "filename_prefix": ("STRING",)}}

    def save(self, latent, filename_prefix):
        video, audio = latent["samples"].tensors
        if video.shape[2] < VIDEO_STEPS or audio.shape[-1] < AUDIO_STEPS:
            raise ValueError("H3 clip is shorter than its continuation tail")
        directory, stem, _, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        filename = f"{stem}-{uuid4().hex}.safetensors"
        save_file({
            "video": video[:, :, -VIDEO_STEPS:].detach().cpu().contiguous(),
            "audio": audio[..., -AUDIO_STEPS:].detach().cpu().contiguous(),
        }, os.path.join(directory, filename))
        return {"ui": {"latents": [{"filename": filename, "subfolder": subfolder, "type": "output"}]}}


class FantasioLoadH3Tail:
    CATEGORY = "Fantasio/video"
    FUNCTION = "anchor"
    RETURN_TYPES = ("CONDITIONING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "positive": ("CONDITIONING",),
            "url": ("STRING",),
            "strength": ("FLOAT", {"default": 0.92, "min": 0.0, "max": 1.0}),
        }, "optional": {"include_audio": ("BOOLEAN", {"default": True})}}

    def anchor(self, positive, url, strength, include_audio=True):
        tail = load(download_bytes(url))
        video, audio = tail["video"], tail["audio"]
        if video.ndim != 5 or video.shape[:3] != (1, 24, VIDEO_STEPS) or audio.shape != (1, 32, 2, AUDIO_STEPS):
            raise ValueError("Invalid H3 continuation tail")
        keyframe = {"resolved_frame_index": 0, "latent": video, "strength": strength}
        if include_audio:
            keyframe["audio_latent"] = audio
        return (node_helpers.conditioning_set_values(positive, {"minimax_keyframes": [keyframe]}, append=True),)
