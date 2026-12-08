import json
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import folder_paths
import numpy as np
import torch
from PIL import Image

from .reel_composite_media import clip_count, clip_frames, encode_frames, finish_audio, screen_frames, write_audio_windows
from .reel_overlay import KIND_CARD, draw_layer
from .reel_timeline import SAMPLE_RATE


class ScreenLayers:
    def __init__(self, captions, site, size):
        self.captions = captions
        self.site = site
        self.size = size
        self.active = None
        self.layer = None
        self.last_card = max((item["from"] for item in captions if item["kind"] == KIND_CARD), default=None)

    def apply(self, image, frame):
        selected = {}
        for index, item in enumerate(self.captions):
            if item["from"] <= frame < item["to"]:
                selected[item.get("key", index)] = item
        if not selected:
            self.active = None
            self.layer = None
            return image
        active = tuple(selected)
        if self.active != active:
            self.active = active
            brand = self.site if any(item["kind"] == KIND_CARD and item["from"] == self.last_card for item in selected.values()) else None
            self.layer = draw_layer(selected.values(), brand).resize(self.size, Image.Resampling.LANCZOS)
        return Image.alpha_composite(image.convert("RGBA"), self.layer).convert("RGB")


def pictures(source, window, size, site):
    count = window["end"] - window["start"]
    if "file" in source:
        yield from clip_frames(source["file"], source["first"], count, size, source.get("crop", False))
    else:
        for image in screen_frames(source, count, site):
            yield image.resize(size, Image.Resampling.LANCZOS)


def assembled_frames(manifest):
    labels = ScreenLayers(manifest["captions"], manifest["site"], manifest["size"])
    last = None
    for window in manifest["windows"]:
        outgoing, incoming = window["left"], window.get("right")
        if last is not None and window["start"] != last:
            raise ValueError("The assembled montage has a gap or overlaps outside a dissolve")
        with ExitStack() as paths:
            left = paths.enter_context(closing(pictures(outgoing, window, manifest["size"], manifest["site"])))
            right = paths.enter_context(closing(pictures(incoming, window, manifest["size"], manifest["site"]))) if incoming else None
            for frame, image in enumerate(left, window["start"]):
                if right is not None:
                    other = next(right)
                    fade = window["fade"]
                    image = Image.blend(image, other, (frame - fade["start"] + 1) / (fade["end"] - fade["start"] + 1))
                yield image if outgoing.get("prefix") else labels.apply(image, frame)
            if right is not None and next(right, None) is not None:
                raise ValueError("Dissolve inputs have unequal frame counts")
        last = window["end"] if not window.get("unmetered") else None


class FantasioReelTimelineAudio:
    CATEGORY = "Fantasio/video"
    FUNCTION = "run"
    RETURN_TYPES = ("AUDIO",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"manifest": ("STRING",)}}

    def run(self, manifest):
        timing = json.loads(manifest)
        start = timing["from"]
        with TemporaryDirectory(prefix="fantasio-reel-sound-") as directory:
            path = Path(directory) / "guide.pcm"
            write_audio_windows(timing["windows"], path, SAMPLE_RATE, start, start + timing["frames"])
            samples = np.fromfile(path, dtype="<f4").reshape(-1, 2).T.copy()
        return ({"waveform": torch.from_numpy(samples).unsqueeze(0), "sample_rate": SAMPLE_RATE},)


class FantasioReelComposite:
    CATEGORY = "Fantasio/video"
    FUNCTION = "run"
    OUTPUT_NODE = True
    RETURN_TYPES = ()

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"manifest": ("STRING",), "filename_prefix": ("STRING",)}}

    def run(self, manifest, filename_prefix):
        manifest = json.loads(manifest)
        manifest["size"] = tuple(manifest["size"])
        size = manifest["size"]
        for window in manifest["windows"]:
            if window["end"] is None:
                window["end"] = clip_count(window["left"])
                window["unmetered"] = True
        directory, prefix, number, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(), *size)
        stem = f"{prefix}_{number:05d}"
        filename = stem + ".mp4"
        with TemporaryDirectory(dir=directory, prefix="reel-composite-") as work:
            working = Path(work)
            video = working / "pictures.mp4"
            encode_frames(assembled_frames(manifest), video, size)
            finish_audio(video, working / filename, manifest["windows"], manifest["sound"])
            (working / filename).replace(Path(directory) / filename)
        return {"ui": {"images": [{"filename": filename, "subfolder": subfolder, "type": "output"}]}}
