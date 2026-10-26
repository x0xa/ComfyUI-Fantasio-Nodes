import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

FRAME_WIDTH = 1080
FRAME_HEIGHT = 1920

COLOR_BACKGROUND = "#0A0A0A"
COLOR_FIELD = "#27272A"
COLOR_BORDER = "#3F3F46"
COLOR_TEXT = "#F8FAFC"
COLOR_PRIMARY = "#05DF72"
COLOR_BLACK = "#000000"
COLOR_WHITE = "#FFFFFF"

LINE_SPACING = 1.2

_fonts = {}


def font(size):
    if size not in _fonts:
        _fonts[size] = ImageFont.truetype(FONT_PATH, size)
    return _fonts[size]


def line_height(size):
    return round(size * LINE_SPACING)


def wrap_text(text, size, max_width):
    face = font(size)
    lines = []
    for paragraph in text.split("\n"):
        lines.extend(_wrap_paragraph(paragraph, face, max_width))
    return lines


def _wrap_paragraph(paragraph, face, max_width):
    lines = []
    current = ""
    for word in paragraph.split(" "):
        candidate = word if current == "" else f"{current} {word}"
        if face.getlength(candidate) <= max_width:
            current = candidate
            continue
        if current != "":
            lines.append(current)
        chunks = _split_long_word(word, face, max_width)
        lines.extend(chunks[:-1])
        current = chunks[-1]
    lines.append(current)
    return lines


def _split_long_word(word, face, max_width):
    chunks = []
    current = ""
    for char in word:
        if face.getlength(current + char) > max_width and current != "":
            chunks.append(current)
            current = char
            continue
        current += char
    chunks.append(current)
    return chunks


def text_block_height(lines, size):
    return len(lines) * line_height(size)


def draw_centered_lines(draw, lines, size, top, color, center_x=FRAME_WIDTH / 2, stroke_width=0, stroke_fill=None):
    face = font(size)
    for index, line in enumerate(lines):
        y = top + index * line_height(size)
        draw.text((center_x, y), line, font=face, fill=color, anchor="ma", stroke_width=stroke_width, stroke_fill=stroke_fill)


def draw_left_lines(draw, lines, size, left, top, color):
    face = font(size)
    for index, line in enumerate(lines):
        y = top + index * line_height(size)
        draw.text((left, y), line, font=face, fill=color, anchor="la")


def blank_frame(color=COLOR_BACKGROUND):
    return Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), color)


def pil_from_tensor(image):
    array = (image.cpu().numpy().clip(0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(array)


def tensor_from_pil(image):
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array)


def new_draw(image):
    return ImageDraw.Draw(image)
