import json

import numpy as np
import torch
from PIL import Image

from .reel_drawing import (
    COLOR_BLACK,
    COLOR_PRIMARY,
    COLOR_WHITE,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    draw_centered_lines,
    draw_left_lines,
    font,
    new_draw,
    text_block_height,
    wrap_text,
)

KIND_CAPTION = "caption"
KIND_CONTACT = "contact"
KIND_MESSAGE_IN = "message_in"
KIND_MESSAGE_OUT = "message_out"
KIND_CARD = "card"
KINDS = (KIND_CAPTION, KIND_CONTACT, KIND_MESSAGE_IN, KIND_MESSAGE_OUT, KIND_CARD)

CAPTION_SIZE = 64
CAPTION_STROKE = 4
CAPTION_TOP = round(FRAME_HEIGHT * 0.18)
CAPTION_WIDTH = round(FRAME_WIDTH * 0.88)

CONTACT_SIZE = 40
CONTACT_BAR_HEIGHT = 120
CONTACT_BAR_COLOR = "#1C1C1E"

BUBBLE_SIZE = 44
BUBBLE_RADIUS = 36
BUBBLE_MARGIN = 48
BUBBLE_PADDING = 32
BUBBLE_MAX_WIDTH = round(FRAME_WIDTH * 0.72)
BUBBLE_TOP = round(FRAME_HEIGHT * 0.30)
BUBBLE_IN_COLOR = "#E9E9EB"
BUBBLE_OUT_COLOR = "#0A84FF"

CARD_SIZE = 72
CARD_WIDTH = round(FRAME_WIDTH * 0.84)

SITE_NAME_SIZE = 96
SITE_NAME_GAP = 48

BLOCK_GAP = 20


def _parse_overlays(overlays_json):
    overlays = json.loads(overlays_json)
    if not isinstance(overlays, list):
        raise ValueError("FantasioReelOverlay overlays_json must be a JSON list")
    for overlay in overlays:
        if overlay["kind"] not in KINDS:
            raise ValueError(f"FantasioReelOverlay got an unknown overlay kind: {overlay['kind']}")
        if overlay["text"] == "":
            raise ValueError("FantasioReelOverlay got an overlay without text")
        if overlay["to"] < overlay["from"]:
            raise ValueError(f"FantasioReelOverlay got an overlay that ends before it starts: {overlay}")
    return sorted(overlays, key=lambda overlay: overlay["from"])


def _last_card_interval(overlays):
    cards = [overlay for overlay in overlays if overlay["kind"] == KIND_CARD]
    if not cards:
        return None
    last = max(cards, key=lambda overlay: overlay["from"])
    return (last["from"], last["to"])


def _is_active(interval, seconds):
    return interval[0] <= seconds < interval[1]


def _draw_captions(draw, captions):
    top = CAPTION_TOP
    for caption in captions:
        lines = wrap_text(caption["text"], CAPTION_SIZE, CAPTION_WIDTH)
        draw_centered_lines(draw, lines, CAPTION_SIZE, top, COLOR_WHITE, stroke_width=CAPTION_STROKE, stroke_fill=COLOR_BLACK)
        top += text_block_height(lines, CAPTION_SIZE) + BLOCK_GAP


def _draw_contacts(draw, contacts):
    for contact in contacts:
        draw.rectangle((0, 0, FRAME_WIDTH, CONTACT_BAR_HEIGHT), fill=CONTACT_BAR_COLOR)
        draw.text((FRAME_WIDTH / 2, CONTACT_BAR_HEIGHT / 2), contact["text"], font=font(CONTACT_SIZE), fill=COLOR_WHITE, anchor="mm")


def _draw_bubbles(draw, messages):
    top = BUBBLE_TOP
    face = font(BUBBLE_SIZE)
    for message in messages:
        lines = wrap_text(message["text"], BUBBLE_SIZE, BUBBLE_MAX_WIDTH - BUBBLE_PADDING * 2)
        text_width = max(face.getlength(line) for line in lines)
        width = round(text_width) + BUBBLE_PADDING * 2
        height = text_block_height(lines, BUBBLE_SIZE) + BUBBLE_PADDING * 2
        incoming = message["kind"] == KIND_MESSAGE_IN
        left = BUBBLE_MARGIN if incoming else FRAME_WIDTH - BUBBLE_MARGIN - width
        fill = BUBBLE_IN_COLOR if incoming else BUBBLE_OUT_COLOR
        text_color = COLOR_BLACK if incoming else COLOR_WHITE
        draw.rounded_rectangle((left, top, left + width, top + height), radius=BUBBLE_RADIUS, fill=fill)
        draw_left_lines(draw, lines, BUBBLE_SIZE, left + BUBBLE_PADDING, top + BUBBLE_PADDING, text_color)
        top += height + BLOCK_GAP


def _draw_card(draw, cards, site_name):
    blocks = [wrap_text(card["text"], CARD_SIZE, CARD_WIDTH) for card in cards]
    heights = [text_block_height(lines, CARD_SIZE) for lines in blocks]
    block_height = sum(heights) + BLOCK_GAP * (len(blocks) - 1)
    top = (FRAME_HEIGHT - block_height) / 2
    for lines, height in zip(blocks, heights):
        draw_centered_lines(draw, lines, CARD_SIZE, top, COLOR_WHITE)
        top += height + BLOCK_GAP
    if site_name is None:
        return
    site_top = (FRAME_HEIGHT + block_height) / 2 + SITE_NAME_GAP
    site_lines = wrap_text(site_name, SITE_NAME_SIZE, CARD_WIDTH)
    draw_centered_lines(draw, site_lines, SITE_NAME_SIZE, site_top, COLOR_PRIMARY)


def _draw_positioned_caption(draw, caption):
    left, top, right, _ = caption["box"]
    width = min(FRAME_WIDTH, max(round((right - left) * FRAME_WIDTH), CAPTION_SIZE * 4))
    center = min(FRAME_WIDTH - width / 2, max(width / 2, (left + right) * FRAME_WIDTH / 2))
    size = CAPTION_SIZE
    lines = wrap_text(caption["text"], size, width)
    while size > 1 and text_block_height(lines, size) > FRAME_HEIGHT:
        size -= 1
        lines = wrap_text(caption["text"], size, width)
    if text_block_height(lines, size) > FRAME_HEIGHT:
        raise ValueError("Lettering cannot fit inside the output frame")
    baseline = min(round(top * FRAME_HEIGHT), FRAME_HEIGHT - text_block_height(lines, size))
    draw_centered_lines(draw, lines, size, baseline, COLOR_WHITE, center_x=center,
                        stroke_width=min(CAPTION_STROKE, max(1, size // 16)), stroke_fill=COLOR_BLACK)


def draw_layer(active, site_name):
    layer = Image.new("RGBA", (FRAME_WIDTH, FRAME_HEIGHT), (0, 0, 0, 0))
    draw = new_draw(layer)
    by_kind = {kind: [overlay for overlay in active if overlay["kind"] == kind] for kind in KINDS}
    _draw_contacts(draw, by_kind[KIND_CONTACT])
    _draw_captions(draw, [caption for caption in by_kind[KIND_CAPTION] if "box" not in caption])
    for caption in by_kind[KIND_CAPTION]:
        if "box" in caption:
            _draw_positioned_caption(draw, caption)
    messages = [overlay for overlay in active if overlay["kind"] in (KIND_MESSAGE_IN, KIND_MESSAGE_OUT)]
    _draw_bubbles(draw, messages)
    if by_kind[KIND_CARD]:
        _draw_card(draw, by_kind[KIND_CARD], site_name)
    return layer


def _render_layer(active, site_name):
    array = np.asarray(draw_layer(active, site_name), dtype=np.float32) / 255.0
    rgb = torch.from_numpy(array[:, :, :3].copy())
    alpha = torch.from_numpy(array[:, :, 3:].copy())
    return rgb, alpha


class FantasioReelOverlay:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
                "overlays_json": ("STRING", {"multiline": True, "default": "[]"}),
                "site_name": ("STRING", {"multiline": False}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = "fantasio/reel"

    def run(self, images, fps, overlays_json, site_name):
        if images.shape[1] != FRAME_HEIGHT or images.shape[2] != FRAME_WIDTH:
            raise ValueError(f"FantasioReelOverlay expects {FRAME_WIDTH}x{FRAME_HEIGHT} frames, got {images.shape[2]}x{images.shape[1]}")

        overlays = _parse_overlays(overlays_json)
        site_interval = _last_card_interval(overlays)
        output = images.clone()
        layers = {}

        for frame_index in range(images.shape[0]):
            seconds = frame_index / fps
            active_indexes = tuple(index for index, overlay in enumerate(overlays) if _is_active((overlay["from"], overlay["to"]), seconds))
            with_site_name = site_interval is not None and _is_active(site_interval, seconds)
            if not active_indexes:
                continue
            key = (active_indexes, with_site_name)
            if key not in layers:
                active = [overlays[index] for index in active_indexes]
                layers[key] = _render_layer(active, site_name if with_site_name else None)
            rgb, alpha = layers[key]
            output[frame_index] = images[frame_index] * (1.0 - alpha) + rgb * alpha

        return (output,)
