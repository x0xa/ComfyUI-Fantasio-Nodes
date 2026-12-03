import os
import subprocess
from tempfile import TemporaryDirectory

import folder_paths
import torch
import comfy.audio
from comfy_api.latest import InputImpl


FPS = 24


class FantasioReelAudioWindow:
    CATEGORY = "Fantasio/video"
    FUNCTION = "window"
    RETURN_TYPES = ("AUDIO",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "start_frame": ("INT", {"min": 0}),
            "frames": ("INT", {"min": 1}),
        }, "optional": {"timeline_frame": ("INT", {"min": 0})}}

    def window(self, audio, start_frame, frames, timeline_frame=None):
        rate = audio["sample_rate"]
        source = audio["waveform"]
        start = (start_frame * rate + FPS // 2) // FPS
        target = start_frame if timeline_frame is None else timeline_frame
        target_start = (target * rate + FPS // 2) // FPS
        target_end = ((target + frames) * rate + FPS // 2) // FPS
        end = start + target_end - target_start
        samples = source[..., start:end]
        samples = torch.nn.functional.pad(samples, (0, end - start - samples.shape[-1]))
        return ({"waveform": samples, "sample_rate": rate},)


# Older queued prompts can still refer to the tensor-based dissolve.
class FantasioReelDissolve:
    CATEGORY = "Fantasio/video"
    FUNCTION = "blend"
    RETURN_TYPES = ("IMAGE", "AUDIO")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"left": ("IMAGE",), "right": ("IMAGE",),
                             "left_audio": ("AUDIO",), "right_audio": ("AUDIO",)}}

    def blend(self, left, right, left_audio, right_audio):
        if left.shape != right.shape:
            raise ValueError("Dissolve inputs must share a frame interval and image size")
        count = left.shape[0]
        weights = torch.arange(1, count + 1, device=left.device, dtype=left.dtype) / (count + 1)
        images = torch.lerp(left, right, weights[:, None, None, None])
        rate = left_audio["sample_rate"]
        length = (count * rate + FPS // 2) // FPS
        tracks = []
        for track in (left_audio, right_audio):
            samples = track["waveform"]
            if track["sample_rate"] != rate:
                samples = comfy.audio.resample(samples, track["sample_rate"], rate)
            samples = samples[..., :length]
            tracks.append(torch.nn.functional.pad(samples, (0, length - samples.shape[-1])))
        fade = torch.linspace(0, 1, length, device=tracks[0].device, dtype=tracks[0].dtype)
        return images, {"waveform": torch.lerp(*tracks, fade), "sample_rate": rate}


SAMPLE_RATE = 32000


def sample_at(frame):
    return (frame * SAMPLE_RATE + FPS // 2) // FPS


class FantasioReelFrameWindow:
    CATEGORY = "Fantasio/video"
    FUNCTION = "window"
    RETURN_TYPES = ("VIDEO",)

    @classmethod
    def INPUT_TYPES(cls):
        frame = ("INT", {"min": 0, "max": 2147483647})
        return {"required": {
            "left": ("VIDEO",), "left_start": ("INT", {"min": -1, "max": 2147483647}), "timeline_start": frame,
            "frames": ("INT", {"min": 1, "max": 2147483647}), "width": frame, "height": frame,
        }, "optional": {
            "right": ("VIDEO",), "right_start": frame, "fade_start": frame, "fade_end": frame,
        }}

    def window(self, left, left_start, timeline_start, frames, width, height,
               right=None, right_start=0, fade_start=0, fade_end=0):
        if left_start == -1:
            left_start = max(0, left.get_frame_count() - frames)
        inputs = [(left, left_start)]
        if right is not None:
            inputs.append((right, right_start))
        command = ["ffmpeg", "-nostdin", "-v", "error", "-filter_complex_threads", "2"]
        filters = []
        samples = sample_at(timeline_start + frames) - sample_at(timeline_start)
        for i, (video, start) in enumerate(inputs):
            seconds, offset = divmod(start, FPS)
            command.extend(["-threads", "2", "-ss", str(seconds), "-i", video.get_stream_source()])
            crop = f",crop={width}:{height}" if width and height else ""
            filters.append(f"[{i}:v:0]trim=start_frame={offset}:end_frame={offset + frames},"
                           f"settb=1/{FPS},setpts=N{crop},setsar=1[v{i}]")
            audio_start = sample_at(offset)
            filters.append(f"[{i}:a:0]aresample={SAMPLE_RATE},aformat=channel_layouts=stereo,"
                           f"atrim=start_sample={audio_start}:end_sample={audio_start + samples},"
                           f"asetpts=PTS-STARTPTS,apad=whole_len={samples},atrim=end_sample={samples}[a{i}]")

        video_label, audio_label = "[v0]", "[a0]"
        if right is not None:
            # The ramp is anchored to the whole dissolve, even when reading just its tail for H3.
            vweight = f"((round(T*{FPS})+{timeline_start - fade_start + 1})/{fade_end - fade_start + 1})"
            filters.append(f"[v0][v1]blend=all_expr='A*(1-{vweight})+B*{vweight}'[mixv]")
            sample_offset = sample_at(timeline_start) - sample_at(fade_start)
            last_sample = sample_at(fade_end) - sample_at(fade_start) - 1
            aweight = f"((n+{sample_offset})/{last_sample})"
            for i, weight in enumerate((f"(1-{aweight})", aweight)):
                filters.append(f"[a{i}]aeval=exprs='val(ch)*{weight}':c=stereo[scaled{i}]")
            filters.append("[scaled0][scaled1]amix=inputs=2:normalize=0[mixa]")
            video_label, audio_label = "[mixv]", "[mixa]"

        # File-backed lossless intermediates keep decoded frames out of the Comfy graph cache.
        temp_root = folder_paths.get_temp_directory()
        os.makedirs(temp_root, exist_ok=True)
        temporary = TemporaryDirectory(dir=temp_root)
        path = os.path.join(temporary.name, "window.avi")
        command.extend(["-filter_complex", ";".join(filters), "-map", video_label, "-map", audio_label,
                        "-c:v", "ffv1", "-threads", "2", "-c:a", "pcm_f32le", path])
        try:
            subprocess.run(command, check=True)
            result = InputImpl.VideoFromFile(path)
            result.window_directory = temporary
            return (result,)
        except BaseException:
            temporary.cleanup()
            raise
