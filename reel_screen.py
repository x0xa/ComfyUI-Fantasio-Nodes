import math

import torch
from PIL import Image

from .reel_drawing import (
    COLOR_BLACK,
    COLOR_BORDER,
    COLOR_FIELD,
    COLOR_PRIMARY,
    COLOR_TEXT,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    blank_frame,
    draw_centered_lines,
    draw_left_lines,
    font,
    new_draw,
    pil_from_tensor,
    tensor_from_pil,
    text_block_height,
    wrap_text,
)

KIND_TYPING = "typing"
KIND_UPLOAD = "upload"

HEADER_TOP = round(FRAME_HEIGHT * 0.04)
HEADER_SIZE = 56
CONTENT_TOP = round(FRAME_HEIGHT * 0.12)
CONTENT_WIDTH = round(FRAME_WIDTH * 0.88)
CONTENT_LEFT = (FRAME_WIDTH - CONTENT_WIDTH) // 2
BOTTOM_MARGIN = round(FRAME_HEIGHT * 0.04)

FIELD_RADIUS = 24
FIELD_BORDER = 2
FIELD_MIN_HEIGHT = 220
FIELD_PADDING = 32
TYPED_SIZE = 44
CURSOR = "|"

BUTTON_GAP = 32
BUTTON_HEIGHT = 110
BUTTON_TEXT_SIZE = 44
BUTTON_GENERATE = "Generate"
BUTTON_TRAIN = "Train"

PHOTO_GAP = 32
FADE_SECONDS = 0.25

UPLOAD_TITLE = "Upload your photos"
UPLOAD_TITLE_SIZE = 56
UPLOAD_GRID_GAP_TOP = 32
UPLOAD_COLUMNS = 3
UPLOAD_TILE = 306
UPLOAD_TILE_GAP = 16
UPLOAD_REVEAL_SHARE = 0.7


def _draw_header(draw, site_name):
    lines = wrap_text(site_name, HEADER_SIZE, CONTENT_WIDTH)
    draw_centered_lines(draw, lines, HEADER_SIZE, HEADER_TOP, COLOR_TEXT)


def _draw_button(draw, top, label):
    draw.rounded_rectangle(
        (CONTENT_LEFT, top, CONTENT_LEFT + CONTENT_WIDTH, top + BUTTON_HEIGHT),
        radius=FIELD_RADIUS,
        fill=COLOR_PRIMARY,
    )
    draw.text(
        (FRAME_WIDTH / 2, top + BUTTON_HEIGHT / 2),
        label,
        font=font(BUTTON_TEXT_SIZE),
        fill=COLOR_BLACK,
        anchor="mm",
    )


def _photo_image(photos, index):
    return pil_from_tensor(photos[index])


def _fit_inside(image, max_width, max_height):
    scale = min(max_width / image.width, max_height / image.height)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.LANCZOS)


def _square_crop(image, side):
    edge = min(image.width, image.height)
    left = (image.width - edge) // 2
    top = (image.height - edge) // 2
    square = image.crop((left, top, left + edge, top + edge))
    return square.resize((side, side), Image.LANCZOS)


class _TypingScreen:
    def __init__(self, typed_text, site_name, frames, fps, photo):
        self.typed_text = typed_text
        self.site_name = site_name
        self.frames = frames
        self.typing_frames = frames / 2
        self.photo_start = math.floor(frames / 2)
        self.fade_frames = max(1, round(fps * FADE_SECONDS))
        full_lines = wrap_text(typed_text + CURSOR, TYPED_SIZE, CONTENT_WIDTH - FIELD_PADDING * 2)
        self.field_height = max(FIELD_MIN_HEIGHT, text_block_height(full_lines, TYPED_SIZE) + FIELD_PADDING * 2)
        self.button_top = CONTENT_TOP + self.field_height + BUTTON_GAP
        photo_top = self.button_top + BUTTON_HEIGHT + PHOTO_GAP
        self.photo = _fit_inside(photo, CONTENT_WIDTH, FRAME_HEIGHT - BOTTOM_MARGIN - photo_top)
        self.photo_position = ((FRAME_WIDTH - self.photo.width) // 2, photo_top)

    def visible_characters(self, frame_index):
        share = min(1.0, frame_index / self.typing_frames)
        return math.floor(len(self.typed_text) * share)

    def photo_opacity(self, frame_index):
        if frame_index < self.photo_start:
            return 0.0
        return min(1.0, (frame_index - self.photo_start + 1) / self.fade_frames)

    def draw(self, characters, opacity):
        image = blank_frame()
        draw = new_draw(image)
        _draw_header(draw, self.site_name)
        draw.rounded_rectangle(
            (CONTENT_LEFT, CONTENT_TOP, CONTENT_LEFT + CONTENT_WIDTH, CONTENT_TOP + self.field_height),
            radius=FIELD_RADIUS,
            fill=COLOR_FIELD,
            outline=COLOR_BORDER,
            width=FIELD_BORDER,
        )
        typed = self.typed_text[:characters] + CURSOR
        lines = wrap_text(typed, TYPED_SIZE, CONTENT_WIDTH - FIELD_PADDING * 2)
        draw_left_lines(draw, lines, TYPED_SIZE, CONTENT_LEFT + FIELD_PADDING, CONTENT_TOP + FIELD_PADDING, COLOR_TEXT)
        _draw_button(draw, self.button_top, BUTTON_GENERATE)
        if opacity > 0.0:
            region = image.crop((*self.photo_position, self.photo_position[0] + self.photo.width, self.photo_position[1] + self.photo.height))
            image.paste(Image.blend(region, self.photo, opacity), self.photo_position)
        return image

    def render(self):
        cache = {}
        frames = []
        for frame_index in range(self.frames):
            key = (self.visible_characters(frame_index), self.photo_opacity(frame_index))
            if key not in cache:
                cache[key] = tensor_from_pil(self.draw(*key))
            frames.append(cache[key])
        return torch.stack(frames)


class _UploadScreen:
    def __init__(self, site_name, frames, photos):
        self.site_name = site_name
        self.frames = frames
        self.tiles = [_square_crop(_photo_image(photos, index), UPLOAD_TILE) for index in range(photos.shape[0])]
        self.grid_left = (FRAME_WIDTH - (UPLOAD_COLUMNS * UPLOAD_TILE + (UPLOAD_COLUMNS - 1) * UPLOAD_TILE_GAP)) // 2
        self.title_lines = wrap_text(UPLOAD_TITLE, UPLOAD_TITLE_SIZE, CONTENT_WIDTH)
        self.grid_top = CONTENT_TOP + text_block_height(self.title_lines, UPLOAD_TITLE_SIZE) + UPLOAD_GRID_GAP_TOP

    def tile_start(self, index):
        return math.floor(index * UPLOAD_REVEAL_SHARE * self.frames / len(self.tiles))

    def visible_tiles(self, frame_index):
        return sum(1 for index in range(len(self.tiles)) if frame_index >= self.tile_start(index))

    def draw(self, visible):
        image = blank_frame()
        draw = new_draw(image)
        _draw_header(draw, self.site_name)
        draw_centered_lines(draw, self.title_lines, UPLOAD_TITLE_SIZE, CONTENT_TOP, COLOR_TEXT)
        for index in range(visible):
            row, column = divmod(index, UPLOAD_COLUMNS)
            left = self.grid_left + column * (UPLOAD_TILE + UPLOAD_TILE_GAP)
            top = self.grid_top + row * (UPLOAD_TILE + UPLOAD_TILE_GAP)
            image.paste(self.tiles[index], (left, top))
        _draw_button(draw, FRAME_HEIGHT - BOTTOM_MARGIN - BUTTON_HEIGHT, BUTTON_TRAIN)
        return image

    def render(self):
        cache = {}
        frames = []
        for frame_index in range(self.frames):
            visible = self.visible_tiles(frame_index)
            if visible not in cache:
                cache[visible] = tensor_from_pil(self.draw(visible))
            frames.append(cache[visible])
        return torch.stack(frames)


class FantasioReelScreen:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "photos": ("IMAGE",),
                "kind": ([KIND_TYPING, KIND_UPLOAD],),
                "typed_text": ("STRING", {"multiline": True, "default": ""}),
                "site_name": ("STRING", {"multiline": False}),
                "frames": ("INT", {"default": 24, "min": 1, "max": 4096}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = "fantasio/reel"

    def run(self, photos, kind, typed_text, site_name, frames, fps):
        if photos.shape[0] == 0:
            raise ValueError("FantasioReelScreen needs at least one photo")

        if kind == KIND_TYPING:
            if typed_text == "":
                raise ValueError("FantasioReelScreen typing screen needs the typed text")
            screen = _TypingScreen(typed_text, site_name, frames, fps, _photo_image(photos, 0))
            return (screen.render(),)

        return (_UploadScreen(site_name, frames, photos).render(),)
