"""Bounded CPU decoding of inline RGB images and short, constant-rate MP4 clips."""

import json
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

# Limit *decoded* bytes, independently of the transport's encoded byte limit.
MAX_PIXELS = 8 << 20
MAX_FRAMES = 32
MAX_MEDIA = 32


def _run(command, data=None):
    try:
        return subprocess.run(
            command,
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=15,
        ).stdout
    except FileNotFoundError as error:
        raise ValueError(f"media decoding requires {command[0]}") from error
    except (subprocess.SubprocessError, OSError) as error:
        raise ValueError("invalid, oversized or unsupported media") from error


def image(data, remaining):
    # Keep codec failures and decompression away from the service process.
    result = _run(
        [
            sys.executable,
            "-I",
            str(Path(__file__).with_name("decode_image.py")),
            str(min(remaining, MAX_PIXELS)),
        ],
        data,
    )
    h, w = np.frombuffer(result, np.dtype("<u4"), count=2)
    return np.frombuffer(result, np.uint8, offset=8).reshape(int(h), int(w), 3)


def _qwen_sample(n, rate):
    count = min(n, max(4, int(n / rate * 2)))
    indices = np.linspace(0, n - 1, count).round().astype(int).tolist()
    times = [
        float((a + b) / (2 * rate))
        for a, b in zip(indices[::2], [*indices, indices[-1]][1::2], strict=True)
    ]
    return indices, times


def video(data, remaining, *, sample=_qwen_sample):
    """Decode only selected frames, pairing adjacent frames after sampling."""
    # MP4 can store its index at the end. Use a private seekable file and
    # force the demuxer, excluding playlist/protocol and external data refs.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "clip.mp4"
        path.write_bytes(data)
        options = [
            "-v",
            "error",
            "-max_alloc",
            str(64 << 20),
            "-protocol_whitelist",
            "file",
            "-f",
            "mov",
            "-enable_drefs",
            "0",
            "-use_absolute_path",
            "0",
            "-threads",
            "1",
            "-max_pixels",
            str(2 << 20),
        ]
        raw = _run(
            [
                "ffprobe",
                *options,
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames",
                "-of",
                "json",
                str(path),
            ]
        )
        try:
            meta = json.loads(raw)["streams"][0]
            w, h, n = (int(meta[k]) for k in ("width", "height", "nb_frames"))
            rate = Fraction(meta["avg_frame_rate"])
            constant = rate == Fraction(meta["r_frame_rate"])
        except (ValueError, IndexError, KeyError, ZeroDivisionError) as error:
            raise ValueError("a constant-rate MP4 video track is required") from error
        if (
            not constant
            or not 0 < rate <= 120
            or not 2 <= n <= 1920
            or n / rate > 16
            or not 0 < w * h <= 2 << 20
            or min(w, h) < 1
            or meta["codec_name"] not in ("h264", "hevc", "mpeg4")
        ):
            raise ValueError(
                "expected a constant-rate H.264, HEVC or MPEG-4 clip "
                "up to 16 seconds and 2 megapixels"
            )
        indices, times = sample(n, rate)
        count = len(indices)
        if count > MAX_FRAMES or w * h * (count + count % 2) > min(
            MAX_PIXELS, remaining
        ):
            raise ValueError("decoded video exceeds pixel budget")
        keep = "+".join(f"eq(n\\,{idx})" for idx in indices)
        expected = w * h * 3 * count
        pixels = _run(
            [
                "ffmpeg",
                "-nostdin",
                *options,
                "-noautorotate",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
                "-filter_threads",
                "1",
                "-vf",
                f"select={keep},scale={w}:{h}",
                "-frames:v",
                str(count),
                "-vsync",
                "0",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-fs",
                str(expected),
                "pipe:1",
            ]
        )
    if len(pixels) != expected:
        raise ValueError("incomplete video frames")
    frames = np.frombuffer(pixels, np.uint8).reshape(count, h, w, 3)
    if count % 2:
        frames = np.concatenate((frames, frames[-1:]))
    return frames, times
