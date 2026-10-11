"""Combine reviewer-simulation GIF clips into one ordered H.264 MP4.

The clip order, frame rate, dimensions, and declared frame counts are read from
``manifest.json``. GIF encoders may collapse repeated opening/ending frames; if
that happened, this script restores those holds before encoding the MP4.

Run from the repository root::

    python scripts/combine_reviewer_simulation_gifs.py

Install the project's video extra first if ``imageio-ffmpeg`` is unavailable::

    python -m pip install -e '.[video]'
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIRECTORY = ROOT / "outputs/reviewer_simulation_samples"
LEGACY_OPENING_HOLD_SECONDS = 0.7
LEGACY_ENDING_HOLD_SECONDS = 1.5


def _load_manifest(directory: Path) -> dict[str, Any]:
    path = directory / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing reviewer-video manifest: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    clips = payload.get("clips")
    if not isinstance(clips, list) or not clips:
        raise ValueError(f"manifest has no ordered clip list: {path}")
    return payload


def _shared_video_properties(clips: list[dict[str, Any]]) -> tuple[int, tuple[int, int]]:
    fps_values = {int(clip["fps"]) for clip in clips}
    dimensions = {(int(clip["width"]), int(clip["height"])) for clip in clips}
    if len(fps_values) != 1:
        raise ValueError(f"clips have inconsistent frame rates: {sorted(fps_values)}")
    if len(dimensions) != 1:
        raise ValueError(f"clips have inconsistent dimensions: {sorted(dimensions)}")
    return fps_values.pop(), dimensions.pop()


def _hold_frames(
    clip: dict[str, Any],
    fps: int,
    opening_seconds: float | None,
    ending_seconds: float | None,
) -> tuple[int, int]:
    opening = (
        round(opening_seconds * fps)
        if opening_seconds is not None
        else int(
            clip.get(
                "opening_hold_frames",
                round(LEGACY_OPENING_HOLD_SECONDS * fps),
            )
        )
    )
    ending = (
        round(ending_seconds * fps)
        if ending_seconds is not None
        else int(
            clip.get(
                "ending_hold_frames",
                round(LEGACY_ENDING_HOLD_SECONDS * fps),
            )
        )
    )
    if opening < 0 or ending < 0:
        raise ValueError("hold-frame counts must be nonnegative")
    return opening, ending


def _decode_gif(path: Path, expected_size: tuple[int, int]) -> list[np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"missing source GIF: {path}")
    frames: list[np.ndarray] = []
    with Image.open(path) as image:
        for index in range(image.n_frames):
            image.seek(index)
            frame = np.asarray(image.convert("RGB"), dtype=np.uint8)
            observed_size = (frame.shape[1], frame.shape[0])
            if observed_size != expected_size:
                raise ValueError(
                    f"{path.name} frame {index} is {observed_size}, expected {expected_size}"
                )
            frames.append(frame.copy())
    if not frames:
        raise ValueError(f"source GIF contains no frames: {path}")
    return frames


def combine(
    directory: Path,
    output: Path,
    *,
    overwrite: bool,
    opening_hold_seconds: float | None,
    ending_hold_seconds: float | None,
    quality: int,
) -> dict[str, Any]:
    """Combine the manifest's ordered GIFs and return verified output metadata."""
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise RuntimeError(
            "imageio-ffmpeg is required; install it with `python -m pip install -e '.[video]'`"
        ) from error

    manifest = _load_manifest(directory)
    clips: list[dict[str, Any]] = manifest["clips"]
    fps, size = _shared_video_properties(clips)
    if not 0 <= quality <= 10:
        raise ValueError("quality must be between 0 and 10")
    if output.suffix.lower() != ".mp4":
        raise ValueError(f"output path must end in .mp4: {output}")
    if output.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.stem}.partial{output.suffix}")
    if temporary.exists():
        temporary.unlink()

    writer = imageio_ffmpeg.write_frames(
        str(temporary),
        size,
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        quality=quality,
        macro_block_size=16,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    total_frames = 0
    sources: list[str] = []
    try:
        for clip in clips:
            source = directory / str(clip["clip"])
            decoded = _decode_gif(source, size)
            opening, ending = _hold_frames(clip, fps, opening_hold_seconds, ending_hold_seconds)
            declared = int(clip["frames"])
            if len(decoded) == declared:
                # A non-optimizing GIF writer retained the repeated frames.
                opening = ending = 0
            elif len(decoded) + opening + ending != declared:
                raise ValueError(
                    f"{source.name}: decoded {len(decoded)} frames plus {opening}+{ending} "
                    f"hold frames does not match manifest count {declared}"
                )
            for _ in range(opening):
                writer.send(decoded[0])
                total_frames += 1
            for frame in decoded:
                writer.send(frame)
                total_frames += 1
            for _ in range(ending):
                writer.send(decoded[-1])
                total_frames += 1
            sources.append(source.name)
    except BaseException:
        writer.close()
        if temporary.exists():
            temporary.unlink()
        raise
    writer.close()
    temporary.replace(output)

    observed_frames, duration = imageio_ffmpeg.count_frames_and_secs(str(output))
    expected_frames = sum(int(clip["frames"]) for clip in clips)
    if total_frames != expected_frames or observed_frames != expected_frames:
        raise RuntimeError(
            f"frame-count verification failed: sent={total_frames}, "
            f"decoded={observed_frames}, expected={expected_frames}"
        )
    expected_duration = expected_frames / fps
    if abs(duration - expected_duration) > 1.0 / fps:
        raise RuntimeError(
            f"duration verification failed: observed={duration}, expected={expected_duration}"
        )
    return {
        "output": str(output),
        "sources": sources,
        "codec": "H.264",
        "pixel_format": "yuv420p",
        "width": size[0],
        "height": size[1],
        "fps": fps,
        "frames": observed_frames,
        "duration_seconds": duration,
        "size_bytes": output.stat().st_size,
    }


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be nonnegative")
    return parsed


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory",
        type=Path,
        default=DEFAULT_DIRECTORY,
        help="directory containing manifest.json and the ordered GIF clips",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="output MP4 path; default: DIRECTORY/reviewer_simulation_combined.mp4",
    )
    parser.add_argument(
        "--opening-hold-seconds",
        type=_nonnegative_float,
        help="override the manifest/default opening hold for every clip",
    )
    parser.add_argument(
        "--ending-hold-seconds",
        type=_nonnegative_float,
        help="override the manifest/default ending hold for every clip",
    )
    parser.add_argument("--quality", type=int, default=8, help="FFmpeg quality 0--10")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    directory = args.directory.resolve()
    output = (
        args.output.resolve()
        if args.output is not None
        else directory / "reviewer_simulation_combined.mp4"
    )
    result = combine(
        directory,
        output,
        overwrite=args.overwrite,
        opening_hold_seconds=args.opening_hold_seconds,
        ending_hold_seconds=args.ending_hold_seconds,
        quality=args.quality,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
