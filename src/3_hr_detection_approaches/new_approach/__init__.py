"""Expose the implementation modules stored in the numbered workflow folder."""

from pathlib import Path

__path__.append(
    str(Path(__file__).resolve().parent / "2_hr_detection_based_on_camera_hardware_noise")
)
