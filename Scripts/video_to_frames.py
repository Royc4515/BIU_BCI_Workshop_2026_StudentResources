"""Standalone helper script to export evenly spaced image frames from a video file.

Zero dependency on Biofeedback Studio or the visualization app.
Supports command-line invocation or double-click / no-arg GUI file + frame count prompt.

Examples:
    python video_to_frames.py my_video.mp4 30
    python video_to_frames.py my_video.mp4 --frames 60 --format jpg --width 1280 --out-dir ./frames

Requirements:
    pip install opencv-python numpy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def _count_frames_sequential(cap: cv2.VideoCapture) -> int:
    count = 0
    while cap.grab():
        count += 1
    return count


def _compute_even_indices(total_frames: int, num_frames: int) -> list[int]:
    if total_frames <= 0:
        raise ValueError("Video contains 0 readable frames.")
    n = max(1, min(int(num_frames), int(total_frames)))
    if n == 1:
        return [0]
    raw = [int(round(v)) for v in np.linspace(0, total_frames - 1, n)]
    return list(dict.fromkeys(raw))


def _resize_frame(
    frame: np.ndarray,
    width: int | None,
    height: int | None,
) -> np.ndarray:
    if width is None and height is None:
        return frame
    h, w = frame.shape[:2]
    if w <= 0 or h <= 0:
        return frame
    if width is not None and height is not None:
        new_w, new_h = max(1, int(width)), max(1, int(height))
    elif width is not None:
        new_w = max(1, int(width))
        new_h = max(1, int(round(h * (new_w / float(w)))))
    else:
        new_h = max(1, int(height))  # type: ignore[arg-type]
        new_w = max(1, int(round(w * (new_h / float(h)))))
    interp = cv2.INTER_AREA if (new_w < w or new_h < h) else cv2.INTER_LINEAR
    return cv2.resize(frame, (new_w, new_h), interpolation=interp)


def extract_evenly_spaced_frames(
    video_path: Path,
    num_frames: int,
    out_dir: Path | None = None,
    *,
    img_format: str = "png",
    prefix: str = "frame_",
    jpeg_quality: int = 92,
    width: int | None = None,
    height: int | None = None,
    overwrite: bool = False,
) -> tuple[Path, list[Path]]:
    """Export `num_frames` evenly spaced frames from `video_path` into `out_dir`."""
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if int(num_frames) < 1:
        raise ValueError("num_frames must be >= 1.")

    ext = img_format.strip().lower().lstrip(".")
    if ext == "jpeg":
        ext = "jpg"
    if ext not in {"png", "jpg"}:
        raise ValueError(f"Unsupported output image format: {img_format!r} (expected 'png' or 'jpg').")

    dest_dir = Path(out_dir) if out_dir is not None else video_path.parent / f"{video_path.stem}_frames"
    dest_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for old in dest_dir.glob(f"{prefix}*.{ext}"):
            if old.is_file():
                old.unlink()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    try:
        total_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if total_frames <= 0:
            total_frames = _count_frames_sequential(cap)
            cap.release()
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise RuntimeError(f"Could not reopen video file: {video_path}")

        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        indices = _compute_even_indices(total_frames, num_frames)
        pad = max(4, len(str(len(indices))))
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(jpeg_quality, 1, 100))] if ext == "jpg" else []

        saved_paths: list[Path] = []
        target_pos = {idx: out_i for out_i, idx in enumerate(indices, start=1)}
        last_target = indices[-1]

        if total_frames <= 10000:
            cur_idx = 0
            while cur_idx <= last_target:
                if not cap.grab():
                    break
                if cur_idx in target_pos:
                    ok, frame = cap.retrieve()
                    if not ok or frame is None:
                        raise RuntimeError(f"Failed to decode frame index {cur_idx} from {video_path}")
                    frame = _resize_frame(frame, width, height)
                    out_file = dest_dir / f"{prefix}{target_pos[cur_idx]:0{pad}d}.{ext}"
                    if not cv2.imwrite(str(out_file), frame, encode_params):
                        raise RuntimeError(f"Failed to write image: {out_file}")
                    saved_paths.append(out_file)
                cur_idx += 1
        else:
            for out_i, frame_idx in enumerate(indices, start=1):
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f"Failed to read frame index {frame_idx} from {video_path}")
                frame = _resize_frame(frame, width, height)
                out_file = dest_dir / f"{prefix}{out_i:0{pad}d}.{ext}"
                if not cv2.imwrite(str(out_file), frame, encode_params):
                    raise RuntimeError(f"Failed to write image: {out_file}")
                saved_paths.append(out_file)

        print(
            f"Exported {len(saved_paths)}/{total_frames} frames ({src_w}x{src_h}) -> {dest_dir}",
            flush=True,
        )
        return dest_dir, saved_paths
    finally:
        cap.release()


def _prompt_interactive() -> tuple[Path, int] | None:
    import tkinter as tk
    from tkinter import filedialog, simpledialog

    root = tk.Tk()
    root.withdraw()
    try:
        chosen = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv *.wmv *.webm *.m4v"),
                ("All Files", "*.*"),
            ],
        )
        if not chosen:
            return None
        n_frames = simpledialog.askinteger(
            "Frame Count",
            "How many evenly spaced frames to export?",
            initialvalue=30,
            minvalue=1,
            maxvalue=100000,
        )
        if n_frames is None:
            return None
        return Path(chosen), int(n_frames)
    finally:
        root.destroy()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export evenly spaced image frames from a video file."
    )
    parser.add_argument("video", nargs="?", type=Path, default=None, help="Input video file path.")
    parser.add_argument(
        "frames_pos",
        nargs="?",
        type=int,
        default=None,
        help="Number of evenly spaced frames to export.",
    )
    parser.add_argument(
        "-n",
        "--frames",
        type=int,
        default=None,
        help="Number of evenly spaced frames to export (alternative to positional argument).",
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=None,
        help="Output folder (default: <video_stem>_frames next to the video).",
    )
    parser.add_argument(
        "--format",
        choices=["png", "jpg"],
        default="png",
        help="Output image format (default: png).",
    )
    parser.add_argument(
        "--prefix",
        default="frame_",
        help="Output filename prefix (default: frame_).",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=92,
        help="JPEG quality 1-100 when --format jpg (default: 92).",
    )
    parser.add_argument("--width", type=int, default=None, help="Optional target image width (px).")
    parser.add_argument("--height", type=int, default=None, help="Optional target image height (px).")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove matching previous exported images in output folder first.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    video = args.video
    num_frames = args.frames if args.frames is not None else args.frames_pos

    if video is None:
        picked = _prompt_interactive()
        if picked is None:
            return 0
        video, num_frames = picked

    if num_frames is None:
        print("Error: please specify the number of frames to export (e.g. 'video_to_frames.py clip.mp4 30').", file=sys.stderr)
        return 2

    try:
        extract_evenly_spaced_frames(
            video_path=video,
            num_frames=num_frames,
            out_dir=args.out_dir,
            img_format=args.format,
            prefix=args.prefix,
            jpeg_quality=args.quality,
            width=args.width,
            height=args.height,
            overwrite=args.overwrite,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
