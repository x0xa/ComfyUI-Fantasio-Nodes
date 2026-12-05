import base64
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from .reel_composite_media import clip_frames
from .reel_drawing import COLOR_BLACK, COLOR_WHITE, draw_centered_lines, font, text_block_height, wrap_text

FRAME_BYTES = 128 * 1024 ** 2
MAX_WINDOW = 24
MIN_POINTS = 6
MIN_VISIBLE = 0.06
MIN_MATCH = 0.50
FLOW_ERROR = 1.5
TRACK_SCALE = 720
MAX_GAP = 24
MIN_FONT = 5
MAX_FONT = 96


def segment_identity(segment):
    return tuple(segment[key] for key in ("caption_key", "part_id", "frame_in", "frame_out"))


def identity_fields(segment):
    return {key: segment[key] for key in ("caption_key", "part_id", "frame_in", "frame_out", "archive_url")}


def archive_identity(segment):
    return tuple(segment[key] for key in ("caption_key", "archive_url", "frame_in", "frame_out"))


def perspective_area(polygon):
    return abs(cv2.contourArea(polygon.astype(np.float32)))


def points_for(gray, quad, visibility):
    region = np.zeros(gray.shape, np.uint8)
    center = quad.mean(axis=0)
    support = center + (quad - center) * 1.8
    cv2.fillConvexPoly(region, support.round().astype(np.int32), 1)
    visible = cv2.resize(visibility.astype(np.uint8), gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
    region &= visible
    return cv2.goodFeaturesToTrack(gray, 100, 0.01, 4, mask=region)


class SurfaceMotion:
    def __init__(self, frame, polygon):
        self.size = np.asarray(frame.size)
        self.gray = self.grayscale(frame)
        self.quad = np.asarray(polygon, np.float32) * np.array(self.gray.shape[::-1])
        self.points = None

    def grayscale(self, frame):
        factor = min(1.0, TRACK_SCALE / max(frame.size))
        return np.asarray(frame.resize(tuple(round(side * factor) for side in frame.size)).convert("L"))

    def locate(self, frame):
        gray = self.grayscale(frame)
        if self.points is None or len(self.points) < MIN_POINTS:
            return None
        current, valid, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None)
        if current is None:
            return None
        back, returned, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, current, None)
        if back is None:
            return None
        good = valid.ravel().astype(bool) & returned.ravel().astype(bool) & (np.linalg.norm((back - self.points).reshape(-1, 2), axis=1) <= FLOW_ERROR)
        if np.count_nonzero(good) < MIN_POINTS:
            return None
        transform, inliers = cv2.findHomography(self.points[good], current[good], cv2.RANSAC, FLOW_ERROR)
        if transform is None or inliers.mean() < MIN_MATCH:
            return None
        quad = cv2.perspectiveTransform(self.quad.astype(np.float32)[None], transform)[0]
        ratio = perspective_area(quad) / max(perspective_area(self.quad), 1)
        if not cv2.isContourConvex(quad) or not 0.5 <= ratio <= 2:
            return None
        return gray, quad

    def advance(self, gray, quad, mask):
        self.gray = gray
        self.quad = quad
        self.points = points_for(gray, quad, mask)

    def pixels(self, quad):
        return (quad * self.size / np.array(self.gray.shape[::-1])).astype(np.float32)


def load_predictor():
    from comfy import model_management
    from sam2.build_sam import build_sam2_video_predictor
    model_management.unload_all_models()
    model_management.soft_empty_cache()
    return build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_s.yaml", os.environ["FANTASIO_REEL_SAM_CHECKPOINT"],
                                      device="cuda", apply_postprocessing=False)


def mask_region(mask, quad):
    shape = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(shape, np.rint(quad).astype(np.int32), 1)
    area = np.count_nonzero(shape)
    intersection = (mask & shape).astype(np.uint8)
    coverage = np.count_nonzero(intersection) / max(area, 1)
    return intersection, coverage


def track_frame(mask, quad):
    visible, coverage = mask_region(mask, quad)
    if coverage < MIN_VISIBLE:
        return None
    x, y, w, h = cv2.boundingRect(visible)
    encoded = cv2.imencode(".png", visible[y:y+h, x:x+w] * 255)[1]
    return {"quad": quad.round(3).tolist(), "offset": [x, y], "mask": base64.b64encode(encoded).decode("ascii")}


def predict_masks(predictor, frames, previous_mask, quad):
    with TemporaryDirectory(prefix="fantasio-sam-") as path, torch.inference_mode():
        for index, image in enumerate(frames):
            image.save(Path(path) / f"{index:04d}.jpg", quality=95)
        state = predictor.init_state(path, offload_video_to_cpu=True, offload_state_to_cpu=True)
        if previous_mask is None:
            floor = quad.min(axis=0)
            ceil = quad.max(axis=0)
            predictor.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=np.concatenate((floor, ceil)),
                                            points=np.array([quad.mean(axis=0)]), labels=np.array([1]))
        else:
            predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=previous_mask)
        try:
            for _, _, logits in predictor.propagate_in_video(state):
                yield (logits[0, 0] > 0).cpu().numpy()
        finally:
            predictor.reset_state(state)


def frame_at(segment, number, size):
    with_frame = clip_frames(segment["file"], segment["first"] + number - segment["frame_in"], 1, size)
    try:
        return next(with_frame)
    finally:
        with_frame.close()


def window_images(segment, offset, stop, direction, size):
    lo, hi = sorted((offset, stop))
    frames = list(clip_frames(segment["file"], segment["first"] + lo - segment["frame_in"], hi - lo + 1, size))
    return frames if direction > 0 else frames[::-1]


def follow_direction(predictor, segment, size, origin, polygon, direction):
    lo, hi = segment["frame_in"], segment["frame_out"] - 1
    boundary = hi if direction > 0 else lo
    limit = max(2, min(MAX_WINDOW, FRAME_BYTES // (size[0] * size[1] * 6)))
    cursor, previous, gap = origin, None, 0
    processed = origin - direction
    motion = SurfaceMotion(frame_at(segment, origin, size), polygon)
    last_quad = motion.pixels(motion.quad)
    while True:
        stop = min(boundary, cursor + limit - 1) if direction > 0 else max(boundary, cursor - limit + 1)
        if (stop - processed) * direction <= 0:
            yield processed, None, True
            return
        frames = window_images(segment, cursor, stop, direction, size)
        confirmed = cursor
        for offset, (picture, mask) in enumerate(zip(frames, predict_masks(predictor, frames, previous, last_quad), strict=True)):
            number = cursor + direction * offset
            if (number - processed) * direction <= 0:
                continue
            found = (motion.gray, motion.quad) if number == origin else motion.locate(picture)
            if found is None:
                _, visibility = mask_region(mask, last_quad)
                gap += 1
                yield number, None, visibility >= MIN_VISIBLE or gap > MAX_GAP
            else:
                gray, quad = found
                pixels = motion.pixels(quad)
                entry = track_frame(mask, pixels)
                if entry is not None:
                    motion.advance(gray, quad, mask)
                    last_quad = pixels
                    confirmed = number
                    previous = mask
                gap = 0
                yield number, entry, number == origin and entry is None
        if stop == boundary:
            break
        processed = stop
        cursor = confirmed


def locate_segment(predictor, segment, size, anchor):
    origin = anchor["frame"]
    polygon = anchor["polygon"]
    track = {}
    uncertain = []
    for direction in (1, -1):
        for frame, mask, lost in follow_direction(predictor, segment, size, origin, polygon, direction):
            track[str(frame)] = mask
            if lost:
                uncertain.append(frame)
    if uncertain or not any(track.values()):
        frame = min(uncertain, key=lambda index: abs(index - origin)) if uncertain else origin
        return None, frame
    return track, origin


def fit_track(segment, item):
    frames = item["frames"]
    frame = item.get("texture_frame")
    if frame is None:
        frame = min(int(n) for n, match in frames.items() if match)
    quad = np.asarray(frames[str(frame)]["quad"], np.float32)
    return frame, text_layout(segment["text"], quad)


def resolve_tracks(manifest, output_track, descriptors, input_path):
    anchors = {segment_identity(entry): entry["anchor"] for entry in manifest["anchors"]}
    saved = {}
    for name in manifest["trackFiles"]:
        with gzip.open(input_path(name), "rt") as source:
            for item in json.load(source):
                saved[archive_identity(item)] = item
    accepted, new, issues = {}, [], []
    predictor = None
    for segment in manifest["surfaces"]:
        key = segment_identity(segment)
        cached = saved.get(archive_identity(segment))
        anchor = anchors.get(key) or segment.get("anchor")
        identity = identity_fields(segment)
        frame = (segment["frame_in"] + segment["frame_out"]) // 2
        reason = "Placement"
        if cached and tuple(cached["size"]) == manifest["size"]:
            frame, layout = fit_track(segment, cached)
            if layout is not None:
                accepted[key] = cached["frames"], layout
                continue
            reason = "TextFit"
        if anchor is not None:
            reason = "Placement"
            if predictor is None:
                predictor = load_predictor()
            track, frame = locate_segment(predictor, segment, manifest["size"], anchor)
            if track is not None:
                item = identity | {"size": manifest["size"], "frames": track, "texture_frame": anchor["frame"]}
                frame, layout = fit_track(segment, item)
                if layout is not None:
                    accepted[key] = track, layout
                    new.append(item)
                    continue
                reason = "TextFit"
        issues.append({key: value for key, value in identity.items() if key != "archive_url"} |
                      {"box": segment["box"], "text": segment["text"], "surface": segment["surface"], "frame": frame,
                       "reason": reason, "output_size": manifest["size"], "clip_frame": segment["first"] + frame - segment["frame_in"]})
    result = {"issues": issues}
    if new:
        with gzip.open(output_track, "wt") as output:
            json.dump(new, output, separators=(",", ":"))
        result["tracks"] = {"file": descriptors, "entries": [identity_fields(item) for item in new]}
    return accepted, result


def text_layout(text, quad):
    width = round(max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3])))
    height = round(max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1])))
    best = None
    low, high = MIN_FONT, min(MAX_FONT, height)
    while low <= high:
        size = (low + high) // 2
        stroke = max(1, size // 18)
        inner_width = width - 2 * stroke
        lines = wrap_text(text, size, inner_width)
        block = text_block_height(lines, size)
        if block + 2 * stroke <= height and all(font(size).getlength(line) <= inner_width for line in lines):
            best = width, height, lines, size, block, stroke
            low = size + 1
        else:
            high = size - 1
    return best


def text_texture(layout):
    width, height, lines, size, block, stroke = layout
    texture = Image.new("RGBA", (width, height))
    draw_centered_lines(ImageDraw.Draw(texture), lines, size, (height - block) / 2,
                        COLOR_WHITE, center_x=width / 2, stroke_width=stroke, stroke_fill=COLOR_BLACK)
    return texture


def apply_surface(image, match, texture):
    quad = np.asarray(match["quad"], np.float32)
    source = np.array([[0, 0], [texture.width, 0], [texture.width, texture.height], [0, texture.height]], np.float32)
    warp = cv2.getPerspectiveTransform(source, quad)
    pixels = cv2.warpPerspective(np.asarray(texture), warp, image.size)
    x, y = match["offset"]
    mask = cv2.imdecode(np.frombuffer(base64.b64decode(match["mask"]), np.uint8), cv2.IMREAD_GRAYSCALE)
    alpha = np.zeros(pixels.shape[:2], np.uint8)
    alpha[y:y + mask.shape[0], x:x + mask.shape[1]] = mask
    pixels[:, :, 3] = cv2.bitwise_and(pixels[:, :, 3], alpha)
    image.paste(Image.fromarray(pixels), (0, 0), Image.fromarray(pixels[:, :, 3]))
