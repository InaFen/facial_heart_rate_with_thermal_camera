"""Functionality:

Creates grayscale videos from ``.asc`` frames or existing thermal ``.npy`` stacks.
Optionally saves parsed ``.asc`` frames as a NumPy stack.

Usage:
    Set the camera type, input/output directories, source mode, and FPS in ``main()``,
    then run this script with Python. Replace the stand-in paths with your own paths.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np


def natural_sort_key(path: Path) -> list[object]:
    parts = re.split(r"(\d+)", path.name)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def parse_asc_frame(
    asc_path: Path,
    frame_width: int,
    frame_height: int,
    data_separator: str,
    data_section_header: str,
) -> np.ndarray:
    text = asc_path.read_text(encoding="latin-1", errors="replace")
    lines = text.splitlines()

    data_start = None

    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped == data_section_header:
            data_start = index + 1
            break

    if data_start is None:
        raise ValueError(f"Missing [Data] section in {asc_path}")

    data_lines = [line for line in lines[data_start:] if line.strip()]
    if len(data_lines) < frame_height:
        raise ValueError(
            f"Not enough data rows in {asc_path}: expected {frame_height}, got {len(data_lines)}"
        )

    frame = np.empty((frame_height, frame_width), dtype=np.float32)
    for row in range(frame_height):
        line = data_lines[row].replace(",", ".")
        values = np.fromstring(line, sep=data_separator, dtype=np.float32)

        if values.size != frame_width and data_separator != "\t":
            values = np.fromstring(line, sep="\t", dtype=np.float32)

        if values.size != frame_width:
            values = np.fromstring(line, sep=" ", dtype=np.float32)

        if values.size != frame_width:
            raise ValueError(
                f"Row {row} in {asc_path} has {values.size} columns, expected {frame_width}"
            )

        frame[row] = values

    return frame


def to_grayscale_uint8(frame_celsius: np.ndarray) -> np.ndarray:
    normalized = cv2.normalize(frame_celsius, None, 0, 255, cv2.NORM_MINMAX)
    frame_gray = normalized.astype(np.uint8)
    # Replicate the single grayscale channel to BGR (R == G == B) so the video
    # stays grayscale, matching thermal_video_generator.py for the lepton camera.
    return cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)


def create_thermal_video(
    input_dir: Path,
    output_dir: Path,
    fps: float,
    frame_width: int,
    frame_height: int,
    data_separator: str,
    data_section_header: str,
    save_npy: bool,
    npy_suffix: str,
) -> Path:
    asc_files = sorted(input_dir.glob("*.asc"), key=natural_sort_key)
    if not asc_files:
        raise ValueError(f"No .asc files found in {input_dir}")

    total_frames = len(asc_files)
    print(f"Found {total_frames} .asc files in {input_dir}")

    output_video = output_dir / f"{input_dir.name}_video_visualization.mp4"
    output_base = output_dir / f"{input_dir.name}{npy_suffix}"

    first_frame = parse_asc_frame(
        asc_files[0],
        frame_width,
        frame_height,
        data_separator,
        data_section_header,
    )
    height, width = first_frame.shape

    output_video.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video), fourcc, float(fps), (width, height))

    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {output_video}")

    writer.write(to_grayscale_uint8(first_frame))

    memmap_array = None
    if save_npy:
        memmap_path = output_base.with_suffix(".npy")
        memmap_array = np.lib.format.open_memmap(
            memmap_path,
            mode="w+",
            dtype=np.float32,
            shape=(total_frames, height, width),
        )
        memmap_array[0] = first_frame

    last_reported = 0
    report_every = max(1, total_frames // 20)
    for index, asc_file in enumerate(asc_files[1:], start=2):
        frame = parse_asc_frame(
            asc_file,
            frame_width,
            frame_height,
            data_separator,
            data_section_header,
        )
        if frame.shape != (height, width):
            raise ValueError(
                f"Frame shape mismatch in {asc_file}: got {frame.shape}, expected {(height, width)}"
            )
        if memmap_array is not None:
            memmap_array[index - 1] = frame
        writer.write(to_grayscale_uint8(frame))

        if index - last_reported >= report_every or index == total_frames:
            elapsed = (index - 1) / fps
            remaining = (total_frames - index) / fps
            percent = (index / total_frames) * 100
            print(
                f"Processed {index}/{total_frames} frames ({percent:.1f}%). "
                f"Elapsed ~{elapsed:.1f}s, remaining ~{remaining:.1f}s"
            )
            last_reported = index

    writer.release()
    print(f"Wrote {len(asc_files)} frames to {output_video} at {fps} FPS")

    if memmap_array is not None:
        memmap_array.flush()
        print(f"Saved numpy array to {output_base.with_suffix('.npy')}")
    return output_video


def create_thermal_video_from_npy(
    npy_path: Path,
    output_dir: Path,
    fps: float,
    npy_suffix: str,
) -> Path:
    """Render a grayscale visualization video from an existing .npy thermal stack.

    The .npy file is expected to hold raw values with shape
    (num_frames, height, width), as written by create_thermal_video when
    ``save_npy`` is enabled.
    """
    frames = np.load(npy_path, mmap_mode="r")
    if frames.ndim != 3:
        raise ValueError(
            f"Expected a 3D array (frames, height, width) in {npy_path}, got shape {frames.shape}"
        )

    total_frames, height, width = frames.shape
    print(f"Loaded {total_frames} frames from {npy_path} (shape {frames.shape})")

    stem = npy_path.stem
    base_name = stem[: -len(npy_suffix)] if stem.endswith(npy_suffix) else stem
    output_video = output_dir / f"{base_name}_video_visualization.mp4"

    output_video.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video), fourcc, float(fps), (width, height))

    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {output_video}")

    last_reported = 0
    report_every = max(1, total_frames // 20)
    for index in range(1, total_frames + 1):
        frame = np.array(frames[index - 1])
        writer.write(to_grayscale_uint8(frame))

        if index - last_reported >= report_every or index == total_frames:
            elapsed = (index - 1) / fps
            remaining = (total_frames - index) / fps
            percent = (index / total_frames) * 100
            print(
                f"Processed {index}/{total_frames} frames ({percent:.1f}%). "
                f"Elapsed ~{elapsed:.1f}s, remaining ~{remaining:.1f}s"
            )
            last_reported = index

    writer.release()
    print(f"Wrote {total_frames} frames to {output_video} at {fps} FPS")
    return output_video


def main() -> None:
    camera_type = "mwir"  # Choose "mwir" or "vario".
    source_mode = "npy"  # Choose "asc" or "npy".
    input_dir = Path("path/to/input")
    output_dir = Path("path/to/output")
    fps = 100.0  # Typical MWIR: 100; typical Vario: 25.
    save_npy = False
    npy_suffix = "_thermal_data_all_frames"
    data_section_header = "[Data]"

    if camera_type == "mwir":
        frame_width, frame_height, data_separator = 640, 512, ";"
    elif camera_type == "vario":
        frame_width, frame_height, data_separator = 640, 480, "\t"
    else:
        raise ValueError(f"Unsupported camera type: {camera_type}")

    if source_mode == "npy":
        npy_files = sorted(input_dir.rglob(f"*{npy_suffix}.npy"))
        if not npy_files:
            npy_files = sorted(input_dir.rglob("*.npy"))
        if not npy_files:
            raise ValueError(f"No .npy files found under {input_dir}")

        total_files = len(npy_files)
        print(f"Found {total_files} .npy files under {input_dir}")

        for index, npy_file in enumerate(npy_files, start=1):
            print(f"[{index}/{total_files}] Processing {npy_file}")
            create_thermal_video_from_npy(
                npy_file,
                output_dir,
                fps=fps,
                npy_suffix=npy_suffix,
            )
        return

    if source_mode != "asc":
        raise ValueError(f"Unsupported source mode: {source_mode}")

    sub_sub_folders = [
        path
        for path in input_dir.glob("*/*")
        if path.is_dir()
    ]
    if not sub_sub_folders:
        raise ValueError(f"No sub-sub-folders found under {input_dir}")

    total_folders = len(sub_sub_folders)
    print(f"Found {total_folders} sub-sub-folders under {input_dir}")

    for index, folder in enumerate(sorted(sub_sub_folders), start=1):
        print(f"[{index}/{total_folders}] Processing {folder}")
        create_thermal_video(
            folder,
            output_dir,
            fps,
            frame_width,
            frame_height,
            data_separator,
            data_section_header,
            save_npy,
            npy_suffix,
        )


if __name__ == "__main__":
    main()
