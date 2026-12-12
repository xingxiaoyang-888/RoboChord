"""Optional MP4 export of recorded camera frames, with no re-simulation."""

from __future__ import annotations

import io
from pathlib import Path

from .episode import Episode


def check_video() -> None:
    try:
        import imageio_ffmpeg
        import PIL
    except ImportError as exc:
        raise ImportError("Install the video extra to record MP4 files") from exc
    if not PIL or not imageio_ffmpeg.get_ffmpeg_exe():
        raise ValueError("FFmpeg is unavailable")


def write_video(episode: Episode, path: Path) -> None:
    import imageio_ffmpeg
    from PIL import Image

    frames = [episode.initial, *(s.observation for s in episode.steps)]
    writer = None
    try:
        for observation in frames:
            if not observation.image:
                raise ValueError("Video requires a JPEG at every step")
            with Image.open(io.BytesIO(observation.image), formats=["JPEG"]) as image:
                if writer is None:
                    size = image.size
                    writer = imageio_ffmpeg.write_frames(
                        str(path), size, fps=8, macro_block_size=2, ffmpeg_log_level="error"
                    )
                    writer.send(None)
                if image.size != size:
                    raise ValueError("Camera size changed during the episode")
                writer.send(image.convert("RGB").tobytes())
    finally:
        if writer is not None:
            writer.close()
    if not path.is_file() or not path.stat().st_size:
        raise ValueError("MP4 encoding failed")
