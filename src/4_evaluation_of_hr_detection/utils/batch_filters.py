"""Path and metadata filters used by folder-structure metric batches."""

import json
from pathlib import Path

import numpy as np


APPROACH_ALIASES: dict[str, str] = {
    "new": "new_approach",
    "new_approach": "new_approach",
    "yang": "yang_et_al",
    "yang_et_al": "yang_et_al",
    "nair": "nair_et_al",
    "nair_et_al": "nair_et_al",
}


def _normalize_approaches(approaches: tuple[str, ...] | str) -> tuple[str, ...]:
    """Map short approach aliases to their full folder names."""
    if isinstance(approaches, str):
        approaches = (approaches,)
    normalized = []
    for approach in approaches:
        key = str(approach).strip().lower()
        normalized.append(APPROACH_ALIASES.get(key, key))
    return tuple(normalized)


def _normalize_camera_filter(
    cameras: tuple[str, ...] | str | None,
) -> set[str] | None:
    """Return lowercase camera names to keep, or ``None`` for all cameras."""
    if cameras is None:
        return None
    if isinstance(cameras, str):
        cameras = (cameras,)
    filtered = {
        str(camera).strip().lower()
        for camera in cameras
        if camera is not None and str(camera).strip()
    }
    return filtered or None


def _camera_subfolder_of(path: Path, results_dir: Path) -> str:
    """Return the camera folder directly below ``results_dir`` for ``path``."""
    try:
        relative = path.relative_to(results_dir)
    except ValueError:
        return ""
    return relative.parts[0].lower() if len(relative.parts) >= 2 else ""


def _normalize_individual_filter(
    individuals: tuple[str, ...] | str | None,
) -> set[str] | None:
    """Return lowercase participant-name fragments to keep, or ``None`` for all."""
    if individuals is None:
        return None
    if isinstance(individuals, str):
        individuals = (individuals,)
    filtered = {
        str(individual).strip().lower()
        for individual in individuals
        if individual is not None and str(individual).strip()
    }
    return filtered or None


def _matches_individual_filter(
    path: Path, individual_filter: set[str] | None
) -> bool:
    """Return whether ``path``'s filename matches any participant fragment."""
    if individual_filter is None:
        return True
    name = path.name.lower()
    return any(fragment in name for fragment in individual_filter)


def _normalize_roi_filter(
    rois: tuple[str, ...] | str | None,
) -> set[str] | None:
    """Return lowercase ROI names to keep, or ``None`` for all ROIs."""
    if rois is None:
        return None
    if isinstance(rois, str):
        rois = (rois,)
    filtered = {
        str(roi).strip().lower()
        for roi in rois
        if roi is not None and str(roi).strip()
    }
    return filtered or None


def _matches_roi_filter(path: Path, roi_filter: set[str] | None) -> bool:
    """Return whether the ROI in the result metadata matches the filter."""
    if roi_filter is None:
        return True
    metadata_path = path.with_suffix(".json")
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        with np.load(path, allow_pickle=False) as archive:
            if "metadata" not in archive.files:
                return False
            metadata = json.loads(str(archive["metadata"].item()))
    if not isinstance(metadata, dict):
        return False
    roi_name = metadata.get("roi_name")
    return roi_name is not None and str(roi_name).strip().lower() in roi_filter
