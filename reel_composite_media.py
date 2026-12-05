import io
import itertools
import subprocess
from pathlib import Path

import av
from PIL import Image, ImageOps

import folder_paths
from .lib import download_bytes
from .reel_drawing import FRAME_HEIGHT, FRAME_WIDTH
from .reel_screen import _TypingScreen, _UploadScreen
from .reel_timeline import FPS, SAMPLE_RATE, sample_at

FFMPEG = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
MASTER_SAMPLE_RATE = 48000


def media_path(file, kind):
    return folder_paths.get_annotated_filepath(f"{file} [{kind}]")


def clip_count(source):
    with av.open(media_path(source["file"], "output")) as video:
        stream = video.streams.video[0]
        return stream.frames or sum(1 for _ in video.decode(stream))


def clip_frames(file, first, count, size, crop=True):
    with av.open(media_path(file, "output")) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 2
        frames = itertools.islice(video.decode(stream), first, first + count)
        seen = 0
        for frame in frames:
            seen += 1
            picture = frame.to_image()
            if crop and picture.width >= size[0] and picture.height >= size[1]:
                x = (picture.width - size[0]) // 2
                y = (picture.height - size[1]) // 2
                yield picture.crop((x, y, x + size[0], y + size[1]))
            else:
                yield ImageOps.fit(picture, size, Image.Resampling.LANCZOS)
        if seen != count:
            raise ValueError(f"Clean video ended at frame {first + seen}, expected {first + count}")


def screen_frames(source, count, site):
    if source["screen"] == "Card":
        card = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT))
        yield from itertools.repeat(card, count)
        return
    photos = (Image.open(io.BytesIO(download_bytes(url, timeout_seconds=60))).convert("RGB") for url in source["photos"])
    if source["screen"] == "TypingScreen":
        screen = _TypingScreen(source["typed"], site, count, FPS, next(photos))
        for index in range(count):
            yield screen.draw(screen.visible_characters(index), screen.photo_opacity(index))
    else:
        screen = _UploadScreen(site, count, photos)
        for index in range(count):
            yield screen.draw(screen.visible_tiles(index))


def master_format(windows):
    formats = {}
    for window in windows:
        for source in (window["left"], window.get("right")):
            if not source or not source.get("sound"):
                continue
            file = media_path(source["file"], "input" if source.get("input") else "output")
            if file in formats:
                continue
            with av.open(file) as media:
                if media.streams.audio:
                    audio = media.streams.audio[0].codec_context
                    channels = audio.layout.nb_channels
                    layout = audio.layout.name if audio.layout.channels[0].name != "NONE" else f"{channels}c"
                    formats[file] = (channels, layout, audio.sample_rate)
    if not formats:
        return MASTER_SAMPLE_RATE, "stereo", 2
    channels, layout, _ = max(formats.values(), key=lambda item: item[0])
    return max(rate for _, _, rate in formats.values()), layout, channels


def input_audio(source, first, samples, sample_rate, layout, at):
    if source.get("sound"):
        file = media_path(source["file"], "input" if source.get("input") else "output")
        with av.open(file) as media:
            if media.streams.audio:
                start = at(first)
                return ["-i", file], (f"aresample={sample_rate},aformat=channel_layouts={layout},"
                                     f"atrim=start_sample={start}:end_sample={start + samples},"
                                     f"asetpts=PTS-STARTPTS,apad=whole_len={samples},atrim=end_sample={samples}")
            if source.get("input"):
                raise ValueError("The approved reel master has no audio stream")
    return ["-f", "lavfi", "-i", f"anullsrc=r={sample_rate}:cl={layout}"], f"atrim=end_sample={samples}"


def write_audio_windows(windows, output, sample_rate, start=0, stop=None, *, layout="stereo", channels=2):
    def at(frame):
        return sample_at(frame) if sample_rate == SAMPLE_RATE else (frame * sample_rate + FPS // 2) // FPS

    written = start
    with output.open("wb") as raw:
        for window in windows:
            if window["start"] != written and stop is not None:
                raise ValueError("The reel sound window has a gap")
            count = window["end"] - window["start"]
            samples = at(written + count) - at(written)
            left = window["left"]
            command, audio = input_audio(left, left.get("first", 0), samples, sample_rate, layout, at)
            right = window.get("right")
            if right:
                inputs, incoming = input_audio(right, right.get("first", 0), samples, sample_rate, layout, at)
                command += inputs
                offset = at(window["start"]) - at(window["fade"]["start"])
                length = at(window["fade"]["end"]) - at(window["fade"]["start"]) - 1
                ramp = f"(n+{offset})/{length}"
                filters = ';'.join((f"[0:a]{audio},aeval=exprs='val(ch)*(1-({ramp}))':c={layout}[outgoing]",
                                    f"[1:a]{incoming},aeval=exprs='val(ch)*({ramp})':c={layout}[incoming]",
                                    "[outgoing][incoming]amix=inputs=2:normalize=0[out]"))
                command += ["-filter_complex", filters, "-map", "[out]"]
            else:
                command += ["-af", audio]
            subprocess.run(FFMPEG + command + ["-f", "f32le", "-"], stdout=raw, check=True)
            written += count
        if stop is not None and written < stop:
            raw.write(bytes((at(stop) - at(written)) * channels * 4))
    return ["-f", "f32le", "-ar", str(sample_rate), "-ac", str(channels), "-channel_layout", layout, "-i", str(output)]


def finish_audio(video, output, windows, sound):
    duration = sum(window["end"] - window["start"] for window in windows) / FPS
    mode = sound["mode"]
    audio = []
    if mode == "Native" and sound["native"]:
        audio = write_audio_windows(windows, Path(video).parent / "native.pcm", SAMPLE_RATE)
    elif mode == "Timeline":
        rate, layout, channels = master_format(sound["windows"])
        audio = write_audio_windows(sound["windows"], Path(video).parent / "master.pcm", rate, layout=layout, channels=channels)
    elif mode == "Silent":
        audio = ["-f", "lavfi", "-i", f"anullsrc=r={SAMPLE_RATE}:cl=stereo"]
    elif mode in ("Original", "Mixed"):
        audio = ["-i", media_path(sound["file"], "input")]
    command = FFMPEG + ["-i", str(video)] + audio + ["-map", "0:v", "-c:v", "copy"]
    if audio:
        command += ["-map", "1:a:0", "-c:a", "aac", "-t", str(duration)]
    subprocess.run(command + ["-movflags", "+faststart", str(output)], check=True)


def encode_frames(images, path, size):
    with av.open(path, "w") as output:
        stream = output.add_stream("libx264", rate=FPS)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.codec_context.thread_count = 2
        for picture in images:
            for packet in stream.encode(av.VideoFrame.from_image(picture)):
                output.mux(packet)
        output.mux(stream.encode())
