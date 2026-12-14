"""Expose the numbered HR-detection source folder under its importable name."""

from pathlib import Path

__path__.append(str(Path(__file__).resolve().parent.parent / "3_hr_detection_approaches"))
