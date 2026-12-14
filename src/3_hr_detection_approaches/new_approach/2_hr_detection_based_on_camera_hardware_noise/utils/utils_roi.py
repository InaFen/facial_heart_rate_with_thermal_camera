"""Functionality:

Provides ROI landmark selection, forehead-mask extension, and mask processing
helpers for thermal-frame data.

Usage:
    Imported by the ROI pipeline and frame-processing utilities. Configure
    forehead settings in ``scripts/run_batch_config.yaml`` and named landmarks
    in ``scripts/roi_landmarks_options.yaml``. This module is not a standalone
    entry point.
"""

from typing import Dict, List
import os
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.hr_detection_approaches.shared.config import Config


PROJECT_ROOT = Path(__file__).resolve().parents[5]
RUN_BATCH_CONFIG_PATH = PROJECT_ROOT / "scripts" / "run_batch_config.yaml"
RUN_BATCH_CONFIG = yaml.safe_load(RUN_BATCH_CONFIG_PATH.read_text(encoding="utf-8"))
FOREHEAD_SETTINGS = RUN_BATCH_CONFIG["roi_processing"]["forehead_extension"]

FOREHEAD_EXTEND_LANDMARKS = set(FOREHEAD_SETTINGS["trigger_landmarks"])
FOREHEAD_TEMP_TOLERANCE_PCT = FOREHEAD_SETTINGS["temperature_tolerance_pct"]
FOREHEAD_MAX_EXTEND_PIXELS = FOREHEAD_SETTINGS["max_extend_pixels"]
FOREHEAD_ROI_NAMES = set(FOREHEAD_SETTINGS["roi_names"])

# Path to the shared ROI landmark definitions file (single source of truth).
ROI_LANDMARKS_OPTIONS_PATH = PROJECT_ROOT / "scripts" / "roi_landmarks_options.yaml"
_ROI_LANDMARKS_OPTIONS_CACHE: Dict[str, List[int]] = None

# Skin temperatures may be stored in different units depending on the camera:
# Celsius (~32, e.g. vario/mwir .npy), Kelvin (~305), or centi-Kelvin (~30500,
# the Lepton's TLinear .gray output). Face skin sits around 20-40 C, so the
# magnitude alone identifies the scale.
_CENTI_KELVIN_MIN_MAGNITUDE = 5000.0  # values this large are centi-Kelvin (Kelvin*100)
_KELVIN_MIN_MAGNITUDE = 150.0         # values this large (but < 5000) are Kelvin
_KELVIN_TO_CELSIUS_OFFSET = 273.15


def _normalize_roi_name(name: str) -> str:
    """Normalize an ROI name for matching (case/space/hyphen insensitive)."""
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def is_forehead_roi(name: str) -> bool:
    """Return True if the ROI name is a forehead-type ROI eligible for extension."""
    return _normalize_roi_name(name) in FOREHEAD_ROI_NAMES


def load_roi_landmarks_options(path: str = None) -> Dict[str, List[int]]:
    """
    Load the named ROI landmark definitions from the shared options file.

    The result is cached when the default path is used. Returns a mapping of
    {roi_name: [landmark indices]}.
    """
    global _ROI_LANDMARKS_OPTIONS_CACHE
    if path is None and _ROI_LANDMARKS_OPTIONS_CACHE is not None:
        return _ROI_LANDMARKS_OPTIONS_CACHE

    file_path = path or ROI_LANDMARKS_OPTIONS_PATH
    options: Dict[str, List[int]] = {}
    if os.path.isfile(file_path):
        with open(file_path, "r") as f:
            data = yaml.safe_load(f) or {}
        # Support both a top-level 'roi_landmarks_options' key and a bare mapping.
        options = data.get("roi_landmarks_options", data) or {}

    if path is None:
        _ROI_LANDMARKS_OPTIONS_CACHE = options
    return options


def get_roi_landmarks_options(configs: Config) -> Dict[str, List[int]]:
    """
    Return the effective ROI landmark options for a run.

    The shared external definitions are used as the base; any explicit inline
    `configs.roi_landmarks_options` mapping is merged on top and takes precedence.
    """
    options = dict(load_roi_landmarks_options())
    inline = getattr(configs, "roi_landmarks_options", None) or {}
    options.update(inline)
    return options


def select_roi_landmarks(
    used_rois: List[str],
    options: Dict[str, List[int]],
    strict: bool = True,
) -> Dict[str, List[int]]:
    """
    Select the landmark definitions for the requested ROI names.

    Parameters:
        used_rois: list of ROI names to select.
        options: mapping of all available ROI landmark definitions.
        strict: if True, raise on an unknown ROI name; if False, silently skip it.

    Returns:
        Mapping {roi_name: [landmark indices]} for the requested ROIs.
    """
    selected: Dict[str, List[int]] = {}
    for rn in used_rois:
        if rn in options:
            selected[rn] = options[rn]
        elif strict:
            raise ValueError(
                f"Requested ROI '{rn}' not found in 'roi_landmarks_options'.\n"
                f"Please add the ROI definition to {ROI_LANDMARKS_OPTIONS_PATH} "
                "(or to an inline 'roi_landmarks_options' mapping in the config)."
            )
    return selected


def _skin_temperature_tolerance_floor(skin_ref: float, tolerance_pct: float) -> float:
    """Scale-aware floor for the forehead-extension stop tolerance.

    The tolerance must be a small *physical* temperature step (a couple of
    degrees) so each column stops at the hairline. Expressing it as a percentage
    of the *absolute* pixel value only works on a Celsius-like scale: on an
    absolute scale (Kelvin / centi-Kelvin) it explodes -- e.g. 5% of 30500
    centi-Kelvin is ~15 K -- so every pixel passes the skin test and the ROI
    grows to the frame edge. That is exactly why the Lepton (centi-Kelvin) ran to
    the top of the frame while Celsius-scale cameras (vario/mwir) worked.

    This applies ``tolerance_pct`` to the Celsius-equivalent skin temperature and
    converts the result back into the data's own units. For Celsius-scale data it
    is identical to ``abs(skin_ref) * tolerance_pct`` (so vario/mwir are
    unchanged); for Kelvin / centi-Kelvin it yields the same small physical step.
    """
    magnitude = abs(skin_ref)
    if magnitude >= _CENTI_KELVIN_MIN_MAGNITUDE:
        # centi-Kelvin: convert to Celsius for the percentage, then back to cK.
        skin_ref_celsius = skin_ref / 100.0 - _KELVIN_TO_CELSIUS_OFFSET
        return abs(skin_ref_celsius) * tolerance_pct * 100.0
    if magnitude >= _KELVIN_MIN_MAGNITUDE:
        # Kelvin: convert to Celsius (a 1 K step equals 1 unit, no scale-back).
        skin_ref_celsius = skin_ref - _KELVIN_TO_CELSIUS_OFFSET
        return abs(skin_ref_celsius) * tolerance_pct
    # Celsius-scale already: original behaviour (vario/mwir unaffected).
    return magnitude * tolerance_pct


def extend_forehead_roi_upward(
    frame: np.ndarray,
    mask: np.ndarray,
    landmark_indices: List[int],
    tolerance_pct: float = FOREHEAD_TEMP_TOLERANCE_PCT,
    max_extend_px: int = FOREHEAD_MAX_EXTEND_PIXELS,
    extend_downward: bool = False,
) -> np.ndarray:
    """
    Extend the forehead ROI toward the hairline following its shape.

    By default the ROI is grown *upward* (decreasing Y), which is correct for an
    upright face. When ``extend_downward`` is True the ROI is grown *downward*
    (increasing Y) instead; this is required for cameras whose frames are stored
    upside down (e.g. the Lepton), where the forehead points downward.

    Instead of growing the whole forehead width as a single rectangular block,
    each column of the forehead is grown independently upward. Because every
    column stops at its own hairline, the resulting upper boundary follows the
    natural (curved) shape of the forehead rather than producing a square.

    Algorithm:
    1. Check that the required forehead landmarks are present; otherwise skip.
    2. Compute a robust reference temperature from the base forehead ROI
       (median + MAD) which represents skin temperature ("mean temperature x").
    3. For each column within the forehead's horizontal span, start at the
       topmost masked pixel of that column and walk upward pixel by pixel.
    4. Keep a pixel while its (locally smoothed) temperature stays similar to
       the skin reference; stop that column as soon as it deviates significantly
       (assumed to be the hairline / end of the forehead).
    5. Clean up the result with a light morphological closing to remove small
       holes / jagged single-pixel artifacts while preserving the overall shape.

    Parameters:
        frame: 2D numpy array (height, width) with temperature/intensity values
        mask: 2D binary mask (height, width) with 255 indicating ROI pixels
        landmark_indices: list of mediapipe landmark indices that define the base forehead
        tolerance_pct: allowed deviation as fraction of the skin reference value
        max_extend_px: maximum pixels to extend (toward the hairline) per column
        extend_downward: if True, grow the ROI downward (increasing Y) instead of
            upward; use this for upside-down recordings such as the Lepton camera

    Returns:
        Extended mask as 2D binary array
    """
    # The ROI must reach the top of the forehead to be extendable. For the full
    # forehead all top landmarks are present; for a left/right forehead only the
    # corresponding side's top landmarks are present. Hence we trigger on ANY
    # overlap with the top-forehead landmark set rather than requiring all of them.
    trigger_set = set(FOREHEAD_EXTEND_LANDMARKS)
    provided_set = set(landmark_indices)
    if not trigger_set & provided_set:
        # ROI does not reach the top of the forehead; nothing to extend.
        print(f"[extend_forehead] No top-forehead landmarks {trigger_set} found in {provided_set}. Skipping extension.")
        return mask

    height, width = frame.shape
    extended_mask = mask.copy()

    # Get all current ROI pixels
    ys, xs = np.where(mask == 255)
    if len(ys) == 0:
        return extended_mask

    frame_f = frame.astype(np.float64)

    # Robust reference temperature of the skin from the base forehead ROI.
    # Median + MAD is far less sensitive to outliers (e.g. a few hair/edge
    # pixels already inside the base mask) than mean + std.
    base_temps = frame_f[ys, xs]
    skin_ref = float(np.median(base_temps))
    mad = float(np.median(np.abs(base_temps - skin_ref)))
    # Convert MAD to a std-equivalent (factor 1.4826) for a sensible spread.
    skin_spread = 1.4826 * mad if mad > 0 else float(np.std(base_temps))

    # Tolerance combines a (scale-aware) percentage of the skin temperature and
    # the natural spread of the forehead skin, so columns may vary as much as the
    # skin itself but stop at the much colder/warmer hairline. The percentage is
    # taken from the Celsius-equivalent temperature so it stays a small physical
    # step on any unit scale (Celsius / Kelvin / centi-Kelvin); using the raw
    # absolute value made the tolerance ~15 K on the Lepton (centi-Kelvin), so the
    # column never detected the hairline and grew to the frame edge.
    tolerance = max(_skin_temperature_tolerance_floor(skin_ref, tolerance_pct), 2.0 * skin_spread)

    # Number of consecutive deviating pixels tolerated before stopping a column.
    # This bridges thin warm artifacts (e.g. stray hair strands) without leaking
    # past the actual hairline.
    max_consecutive_outliers = 2

    # --- Vectorized per-column upward growth -------------------------------
    # Vertically smooth the frame once (3-row window) instead of recomputing a
    # local mean for every candidate pixel. Edges use the clamped (available)
    # window, matching the previous per-pixel behaviour.
    sm = frame_f.copy()
    if height >= 3:
        sm[1:-1, :] = (frame_f[:-2, :] + frame_f[1:-1, :] + frame_f[2:, :]) / 3.0
        sm[0, :] = (frame_f[0, :] + frame_f[1, :]) / 2.0
        sm[-1, :] = (frame_f[-1, :] + frame_f[-2, :]) / 2.0

    # Starting masked pixel per column (vectorized): the start of each climb.
    # Columns absent from the base mask are skipped to keep the shape faithful.
    # Upward growth starts at the topmost pixel of each column; downward growth
    # (upside-down frames, e.g. Lepton) starts at the bottommost pixel instead.
    order = np.lexsort((ys, xs))  # sort by column, then row (ascending within column)
    xs_sorted = xs[order]
    ys_sorted = ys[order]
    col_change = np.nonzero(np.diff(xs_sorted))[0]
    first_idx = np.concatenate(([0], col_change + 1))             # topmost y per column
    last_idx = np.concatenate((col_change, [xs_sorted.size - 1])) # bottommost y per column
    cols = xs_sorted[first_idx]                 # unique columns present
    start_y = ys_sorted[last_idx] if extend_downward else ys_sorted[first_idx]
    n_cols = cols.size

    if n_cols and max_extend_px > 0:
        # Candidate pixel y for every (step, column). Upward: y = start_y - step;
        # downward (upside-down frame): y = start_y + step.
        steps = np.arange(1, max_extend_px + 1)[:, None]          # (S, 1)
        if extend_downward:
            cand_y = start_y[None, :] + steps                     # (S, n_cols)
            valid = cand_y <= (height - 1)
        else:
            cand_y = start_y[None, :] - steps                     # (S, n_cols)
            valid = cand_y >= 0
        cand_y_clamped = np.clip(cand_y, 0, height - 1)

        # "Good" = looks like forehead skin (and still inside the image).
        vals = sm[cand_y_clamped, cols[None, :]]                  # (S, n_cols)
        good = (np.abs(vals - skin_ref) <= tolerance) & valid

        # Terminate a column at the first run of (max_consecutive_outliers + 1)
        # consecutive bad pixels (the hairline). A pixel is accepted iff it is
        # good and lies before that termination step.
        bad = ~good
        run = max_consecutive_outliers + 1
        triple = np.zeros_like(bad)
        if bad.shape[0] >= run:
            acc = bad[run - 1:].copy()
            for k in range(1, run):
                acc &= bad[run - 1 - k: bad.shape[0] - k]
            triple[run - 1:] = acc
        has_term = triple.any(axis=0)
        cutoff = np.where(has_term, triple.argmax(axis=0), max_extend_px)

        step_idx = np.arange(max_extend_px)[:, None]
        accepted = good & (step_idx < cutoff[None, :])

        ys_acc = cand_y[accepted]
        xs_acc = np.broadcast_to(cols[None, :], accepted.shape)[accepted]
        extended_mask[ys_acc, xs_acc] = 255

    # Light morphological closing to smooth the upper boundary and fill the small
    # one-pixel gaps left by the per-column growth, without changing the shape.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    extended_mask = cv2.morphologyEx(extended_mask, cv2.MORPH_CLOSE, kernel)

    return extended_mask


def apply_roi_masks_to_npy_frames(
    frame_stack: np.ndarray,
    roi_mask_log: List[Dict[str, np.ndarray]],
    roi_landmarks: Dict[str, List[int]] = None,
    extend_forehead_downward: bool = False,
) -> List[Dict[str, Dict[str, object]]]:
    """
    Apply ROI masks to a precomputed numeric frame stack from a .npy file.
    
    Parameters:
        frame_stack: 3D numpy array of shape (n_frames, height, width) containing numeric frame data
        roi_mask_log: list of per-frame ROI masks where each entry is a dict {roi_name: mask_array}
        roi_landmarks: optional dict mapping ROI name to list of landmark indices (for forehead extension)
        extend_forehead_downward: if True, grow the forehead downward (for upside-down recordings such as the Lepton)
    
    Returns:
        roi_pixel_data: list (per frame) of dicts {roi_name: {"coords", "adc_values", "mean_value"}}
    """
    if frame_stack.ndim != 3:
        raise ValueError(f"Expected 3D frame stack, got shape {frame_stack.shape}")
    
    n_frames, height, width = frame_stack.shape
    
    if len(roi_mask_log) != n_frames:
        raise ValueError(f"Frame stack has {n_frames} frames but ROI mask log has {len(roi_mask_log)} entries")
    
    roi_pixel_data: List[Dict[str, Dict[str, object]]] = []
    
    for frame_idx, (frame, masks) in enumerate(zip(frame_stack, roi_mask_log)):
        frame_data: Dict[str, Dict[str, object]] = {}
        
        for roi_name, mask in masks.items():
            if mask.shape != frame.shape:
                raise ValueError(f"Mask shape {mask.shape} does not match frame shape {frame.shape} for ROI {roi_name}")
            
            # Apply forehead upward extension if applicable (forehead / left_forehead / right_forehead).
            # Each forehead-type ROI is expanded independently using only its own mask.
            if is_forehead_roi(roi_name) and roi_landmarks and roi_name in roi_landmarks:
                #print(f"[NPY] Extending forehead ROI '{roi_name}' for frame {frame_idx} with {len(roi_landmarks[roi_name])} landmarks")
                mask = extend_forehead_roi_upward(
                    frame=frame,
                    mask=mask,
                    landmark_indices=roi_landmarks[roi_name],
                    extend_downward=extend_forehead_downward,
                )
            
            ys, xs = np.where(mask == 255)
            coords = list(zip(xs.tolist(), ys.tolist()))
            values = frame[ys, xs].astype(np.float64)
            mean_value = np.mean(values) if len(values) > 0 else 0.0
            
            frame_data[roi_name] = {
                "coords": coords,
                "adc_values": values.tolist(),
                "mean_value": mean_value,
            }
        
        roi_pixel_data.append(frame_data)
    
    return roi_pixel_data


def write_roi_tracked_video_from_npy_frames(
    frame_stack: np.ndarray,
    roi_mask_log: List[Dict[str, np.ndarray]],
    output_path: str,
    fps: float,
    start_frame: int = 0,
    end_frame: int = None,
) -> None:
    """Write a masked video from a precomputed numeric frame stack using ROI masks."""
    if frame_stack.ndim != 3:
        raise ValueError(f"Expected 3D frame stack, got shape {frame_stack.shape}")

    num_frames = frame_stack.shape[0]
    if start_frame < 0:
        raise ValueError("start_frame must be >= 0")

    if end_frame is None:
        end_frame = num_frames

    if end_frame < start_frame:
        raise ValueError("end_frame must be >= start_frame")

    if end_frame > num_frames:
        raise ValueError(f"end_frame {end_frame} exceeds available frames {num_frames}")

    frames_slice = frame_stack[start_frame:end_frame]
    if len(roi_mask_log) == num_frames:
        masks_slice = roi_mask_log[start_frame:end_frame]
    else:
        masks_slice = roi_mask_log

    if len(frames_slice) != len(masks_slice):
        raise ValueError(
            f"Mismatch between frames ({len(frames_slice)}) and masks ({len(masks_slice)}) in selected range"
        )

    if not len(frames_slice):
        return

    first_mask = next(iter(masks_slice[0].values()))
    height, width = first_mask.shape

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for frame, masks in zip(frames_slice, masks_slice):
        vmin, vmax = np.percentile(frame, [1, 99])
        frame_clipped = np.clip(frame, vmin, vmax)
        frame_norm = cv2.normalize(frame_clipped, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        combined_mask = np.zeros(frame_norm.shape, dtype=np.uint8)
        for mask in masks.values():
            combined_mask = cv2.bitwise_or(combined_mask, mask)

        frame_bgr = cv2.cvtColor(frame_norm, cv2.COLOR_GRAY2BGR)
        overlay = frame_bgr.copy()
        overlay[combined_mask > 0] = (0, 255, 0)
        frame_bgr = cv2.addWeighted(overlay, 0.35, frame_bgr, 0.65, 0)
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame_bgr, contours, -1, (0, 255, 0), 2)
        out.write(frame_bgr)

    out.release()
    print(f"Saved ROI tracked video (from npy frames) to: {output_path}")

