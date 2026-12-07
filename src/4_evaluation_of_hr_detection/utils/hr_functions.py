"""Heart-rate peak detection, matching, and agreement calculations."""

from pathlib import Path
import sys
from typing import Dict, Tuple

import numpy as np

from utils.signal_metrics import compute_metrics_with_optional_bland_altman

try:
    from src.hr_detection_approaches.reimplementations.yang_et_al.utils.utils_ground_truth import detect_peaks_in_signal
except ModuleNotFoundError:  # Running the metric modules directly.
    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root))
    from src.hr_detection_approaches.reimplementations.yang_et_al.utils.utils_ground_truth import detect_peaks_in_signal

# Default scipy peak detector parameters for ECG ground truth.
PEAK_DISTANCE_GT = 0.5
PEAK_PROMINENCE_GT = 1.0

# Per-recording overrides support ECGs with atypical amplitude scales or weak peaks.
RELAXED_GT_FIND_PEAKS_SETTINGS: dict[str, dict[str, float | None]] = {
    "mwir/Ina_20_4_3_thermal_data_all_frames": {
        "distance": 0.25,      # allow closer beats (up to ~240 bpm)
        "prominence": 0.4,     # works on Ina's ~21.8 amplitude scale
    },
    "mwir/Julian_31_03_2_Ascii_thermal_data_all_frames": {
        "distance": 0.4,       # wider spacing suits this recording
        "prominence": 0.0005,  # matched to Julian's tiny ~0.002 amplitude scale
    },
}


# Difference threshold used when measuring time spent in HR agreement.
HR_AGREEMENT_MAX_BPM_DIFF = 5.0


def _relaxed_find_peaks_settings_for_path(
    source_path: str | Path | None,
) -> dict[str, float | None] | None:
    """Return the per-recording relaxed find_peaks settings for ``source_path``.

    A few mwir ECG ground-truth recordings (keys of
    ``RELAXED_GT_FIND_PEAKS_SETTINGS``) have an atypical amplitude scale / weak
    R-peaks, so the default ``PEAK_DISTANCE_GT`` / ``PEAK_PROMINENCE_GT`` under- or
    over-detect their beats. Each such recording has its OWN ``distance`` /
    ``prominence``. Returns that settings dict when ``source_path`` matches one of
    the fragments (case-insensitive, slash-agnostic), else ``None``.
    """
    if source_path is None:
        return None
    normalized_path = str(source_path).replace("\\", "/").lower()
    for fragment, settings in RELAXED_GT_FIND_PEAKS_SETTINGS.items():
        if fragment.lower() in normalized_path:
            return settings
    return None


def detect_ground_truth_peaks(
    gt_segment: np.ndarray,
    fs: float,
    method: str = "find_peaks",
    source_path: str | Path | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect R-peaks in the ECG ground-truth segment using the chosen method.

    ``method`` selects the algorithm:
      * "find_peaks" -> ``scipy.signal.find_peaks`` via ``detect_peaks_in_signal``
        (uses the module-level ``PEAK_DISTANCE_GT`` / ``PEAK_PROMINENCE_GT``).
      * "staple"     -> the STAPLE consensus of several QRS detectors
        (``src/metrics/staple_r_peaks.py``); more robust on noisy/pathological ECG.

    ``source_path`` is the path of the npz/recording being evaluated. When
    ``method="find_peaks"`` and it matches one of ``RELAXED_GT_FIND_PEAKS_SETTINGS``,
    that recording's OWN relaxed ``distance`` / ``prominence`` are used instead (a
    few mwir recordings whose ECG the defaults under-/over-detect, each on its own
    amplitude scale).

    Both branches return ``(peaks, peak_times)`` with peak sample indices into
    ``gt_segment`` and times in seconds relative to the segment start (identical
    convention), so the result is interchangeable at the call site.
    """
    normalized = str(method).strip().lower()
    if normalized == "staple":
        try:
            from src.metrics.utils.staple_r_peaks import detect_r_peaks_staple
        except ModuleNotFoundError:  # pragma: no cover - allows running file directly
            from src.metrics.utils.staple_r_peaks import detect_r_peaks_staple  # type: ignore
        return detect_r_peaks_staple(gt_segment, fs, min_distance_s=PEAK_DISTANCE_GT)
    if normalized in ("find_peaks", "findpeaks", "scipy", ""):
        min_distance_s = PEAK_DISTANCE_GT
        prominence = PEAK_PROMINENCE_GT
        relaxed_settings = _relaxed_find_peaks_settings_for_path(source_path)
        if relaxed_settings is not None:
            min_distance_s = relaxed_settings["distance"]
            prominence = relaxed_settings["prominence"]
            print(
                f"[metric_pipeline] Relaxed find_peaks GT settings "
                f"(min_distance_s={min_distance_s}, prominence={prominence}) for: {source_path}"
            )
        return detect_peaks_in_signal(
            gt_segment, fs, min_distance_s=min_distance_s, prominence=prominence
        )
    raise ValueError(
        f"gt_peak_method must be 'find_peaks' or 'staple', got {method!r}."
    )


def instantaneous_hr_from_peak_times(peak_times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute instantaneous HR (bpm) and timestamps from peak times.

    For consecutive peaks p[i], p[i+1], IBI = p[i+1] - p[i],
    HR = 60 / IBI and timestamp is midpoint (p[i] + p[i+1]) / 2.
    """
    peak_times = np.asarray(peak_times, dtype=float)
    if peak_times.size < 2:
        return np.array([], dtype=float), np.array([], dtype=float)

    ibi = np.diff(peak_times)
    valid = ibi > 0
    if valid.sum() == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    hr_inst = 60.0 / ibi[valid]
    hr_times = (peak_times[:-1][valid] + peak_times[1:][valid]) / 2.0
    return hr_inst.astype(float), hr_times.astype(float)


def compute_hr_agreement_over_time(
    gt_ihr_times: np.ndarray,
    gt_ihr: np.ndarray,
    pred_ihr_times: np.ndarray,
    pred_ihr: np.ndarray,
    time_grid: np.ndarray,
    max_bpm_diff: float = HR_AGREEMENT_MAX_BPM_DIFF,
) -> Dict[str, object]:
    """Find where predicted & ground-truth instantaneous HR agree within ``max_bpm_diff``.

    Both instantaneous-HR series are linearly interpolated onto ``time_grid`` (the dense
    signal time axis). Only grid samples that lie inside BOTH series' time spans are
    "comparable" -- outside those spans the instantaneous HR is undefined. A grid sample
    is "in agreement" when it is comparable AND the absolute HR difference there is
    ``<= max_bpm_diff`` bpm. The total agreement duration is simply the number of
    in-agreement grid samples times the grid spacing, i.e. how many seconds of the
    signal track the ground-truth HR to within ``max_bpm_diff`` bpm.

    Returns a dict with:
      - ``abs_diff``: |pred - gt| on the grid (NaN where not comparable),
      - ``comparable_mask`` / ``agreement_mask``: bool arrays over ``time_grid``,
      - ``agreement_seconds`` / ``comparable_seconds``: durations in seconds,
      - ``agreement_fraction``: agreement_seconds / comparable_seconds (NaN if none),
      - ``max_bpm_diff``: the threshold used.
    """
    time_grid = np.asarray(time_grid, dtype=float)
    gt_ihr_times = np.asarray(gt_ihr_times, dtype=float)
    gt_ihr = np.asarray(gt_ihr, dtype=float)
    pred_ihr_times = np.asarray(pred_ihr_times, dtype=float)
    pred_ihr = np.asarray(pred_ihr, dtype=float)

    n = int(time_grid.size)
    abs_diff = np.full(n, np.nan, dtype=float)
    comparable_mask = np.zeros(n, dtype=bool)
    agreement_mask = np.zeros(n, dtype=bool)

    dt = float(np.median(np.diff(time_grid))) if time_grid.size >= 2 else 0.0

    if gt_ihr_times.size >= 2 and pred_ihr_times.size >= 2 and dt > 0:
        # Overlap of the two series' time spans = where both HRs are defined.
        lo = max(float(gt_ihr_times.min()), float(pred_ihr_times.min()))
        hi = min(float(gt_ihr_times.max()), float(pred_ihr_times.max()))
        if hi > lo:
            comparable_mask = (time_grid >= lo) & (time_grid <= hi)
            if np.any(comparable_mask):
                gt_on_grid = np.interp(time_grid, gt_ihr_times, gt_ihr)
                pred_on_grid = np.interp(time_grid, pred_ihr_times, pred_ihr)
                diff = np.abs(pred_on_grid - gt_on_grid)
                abs_diff = np.where(comparable_mask, diff, np.nan)
                agreement_mask = comparable_mask & (abs_diff <= float(max_bpm_diff))

    agreement_seconds = float(np.count_nonzero(agreement_mask) * dt)
    comparable_seconds = float(np.count_nonzero(comparable_mask) * dt)
    agreement_fraction = (
        agreement_seconds / comparable_seconds if comparable_seconds > 0 else float("nan")
    )
    return {
        "abs_diff": abs_diff,
        "comparable_mask": comparable_mask,
        "agreement_mask": agreement_mask,
        "agreement_seconds": agreement_seconds,
        "comparable_seconds": comparable_seconds,
        "agreement_fraction": agreement_fraction,
        "max_bpm_diff": float(max_bpm_diff),
    }


def _is_finite_scalar(value) -> bool:
    """Safely test whether a (possibly non-numeric) value is finite.

    Returns False for values that cannot be converted to float.
    """
    try:
        v = float(value)
    except Exception:
        return False
    return np.isfinite(v)


def match_by_timestamp_tolerance(
    gt_values: np.ndarray,
    gt_times: np.ndarray,
    pred_values: np.ndarray,
    pred_times: np.ndarray,
    tolerance_ms: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Match predicted values to ground-truth values by nearest timestamp within tolerance.

    Returns:
    - matched_gt_values
    - matched_pred_values
    - matched_gt_times
    - matched_pred_times
    """
    gt_values = np.asarray(gt_values, dtype=float)
    gt_times = np.asarray(gt_times, dtype=float)
    pred_values = np.asarray(pred_values, dtype=float)
    pred_times = np.asarray(pred_times, dtype=float)

    if gt_values.size == 0 or pred_values.size == 0:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
        )

    tol_s = float(tolerance_ms) / 1000.0
    pred_used = np.zeros(pred_times.shape[0], dtype=bool)

    matched_gt_vals = []
    matched_pred_vals = []
    matched_gt_t = []
    matched_pred_t = []

    # iterate through GT timestamps and find nearest unmatched prediction within tolerance
    for i in range(gt_times.shape[0]):
        dt = np.abs(pred_times - gt_times[i])
        dt[pred_used] = np.inf
        j = int(np.argmin(dt))
        try:
            dtj = float(dt[j])
        except Exception:
            # non-numeric timestamp encountered; skip
            continue
        if np.isfinite(dtj) and dtj <= tol_s:
            matched_gt_vals.append(gt_values[i])
            matched_pred_vals.append(pred_values[j])
            matched_gt_t.append(gt_times[i])
            matched_pred_t.append(pred_times[j])
            pred_used[j] = True

    return (
        np.asarray(matched_gt_vals, dtype=float),
        np.asarray(matched_pred_vals, dtype=float),
        np.asarray(matched_gt_t, dtype=float),
        np.asarray(matched_pred_t, dtype=float),
    )


def match_by_nearest_timestamp(
    gt_values: np.ndarray,
    gt_times: np.ndarray,
    pred_values: np.ndarray,
    pred_times: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Match each ground-truth value to the closest prediction and vice versa.

    This keeps all ground-truth points by matching each one to its nearest prediction,
    and also keeps all predicted points by matching each one to its nearest ground-truth
    value. The returned dictionary contains both directions so neither side is lost.
    """
    gt_values = np.asarray(gt_values, dtype=float)
    gt_times = np.asarray(gt_times, dtype=float)
    pred_values = np.asarray(pred_values, dtype=float)
    pred_times = np.asarray(pred_times, dtype=float)

    if gt_values.size == 0 or pred_values.size == 0:
        empty = np.array([], dtype=float)
        return {
            "gt_to_pred_gt_values": empty,
            "gt_to_pred_pred_values": empty,
            "gt_to_pred_gt_times": empty,
            "gt_to_pred_pred_times": empty,
            "pred_to_gt_pred_values": empty,
            "pred_to_gt_gt_values": empty,
            "pred_to_gt_pred_times": empty,
            "pred_to_gt_gt_times": empty,
        }

    gt_to_pred_gt_vals = []
    gt_to_pred_pred_vals = []
    gt_to_pred_gt_t = []
    gt_to_pred_pred_t = []

    for i in range(gt_times.shape[0]):
        dt = np.abs(pred_times - gt_times[i])
        j = int(np.argmin(dt))
        gt_to_pred_gt_vals.append(gt_values[i])
        gt_to_pred_pred_vals.append(pred_values[j])
        gt_to_pred_gt_t.append(gt_times[i])
        gt_to_pred_pred_t.append(pred_times[j])

    pred_to_gt_pred_vals = []
    pred_to_gt_gt_vals = []
    pred_to_gt_pred_t = []
    pred_to_gt_gt_t = []

    for i in range(pred_times.shape[0]):
        dt = np.abs(gt_times - pred_times[i])
        j = int(np.argmin(dt))
        pred_to_gt_pred_vals.append(pred_values[i])
        pred_to_gt_gt_vals.append(gt_values[j])
        pred_to_gt_pred_t.append(pred_times[i])
        pred_to_gt_gt_t.append(gt_times[j])

    return {
        "gt_to_pred_gt_values": np.asarray(gt_to_pred_gt_vals, dtype=float),
        "gt_to_pred_pred_values": np.asarray(gt_to_pred_pred_vals, dtype=float),
        "gt_to_pred_gt_times": np.asarray(gt_to_pred_gt_t, dtype=float),
        "gt_to_pred_pred_times": np.asarray(gt_to_pred_pred_t, dtype=float),
        "pred_to_gt_pred_values": np.asarray(pred_to_gt_pred_vals, dtype=float),
        "pred_to_gt_gt_values": np.asarray(pred_to_gt_gt_vals, dtype=float),
        "pred_to_gt_pred_times": np.asarray(pred_to_gt_pred_t, dtype=float),
        "pred_to_gt_gt_times": np.asarray(pred_to_gt_gt_t, dtype=float),
    }


def _ihr_time_and_peak_pairs_from_peak_times(
    peak_times: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map instantaneous-HR timestamps back to the two peaks forming each interval.

    Returns:
        ihr_times: shape (n_intervals,)
        left_peak_indices: indices into peak_times
        right_peak_indices: indices into peak_times
    """
    peak_times = np.asarray(peak_times, dtype=float)
    if peak_times.size < 2:
        return (
            np.array([], dtype=float),
            np.array([], dtype=int),
            np.array([], dtype=int),
        )

    ibi = np.diff(peak_times)
    valid = ibi > 0
    if valid.sum() == 0:
        return (
            np.array([], dtype=float),
            np.array([], dtype=int),
            np.array([], dtype=int),
        )

    ihr_times = (peak_times[:-1][valid] + peak_times[1:][valid]) / 2.0
    left = np.nonzero(valid)[0].astype(int)
    right = (left + 1).astype(int)
    return ihr_times.astype(float), left, right


def _nearest_index(sorted_values: np.ndarray, query_value: float) -> int:
    """Return index of nearest value in a sorted 1D array."""
    if sorted_values.size == 0:
        raise ValueError("sorted_values must be non-empty")
    pos = int(np.searchsorted(sorted_values, query_value))
    if pos <= 0:
        return 0
    if pos >= sorted_values.size:
        return int(sorted_values.size - 1)
    left = pos - 1
    right = pos
    if abs(sorted_values[right] - query_value) <= abs(sorted_values[left] - query_value):
        return right
    return left


def _match_and_score_ihr(
    gt_ihr: np.ndarray,
    gt_ihr_times: np.ndarray,
    pred_ihr: np.ndarray,
    pred_ihr_times: np.ndarray,
    tolerance_ms: float,
) -> Dict[str, object]:
    """Match predicted vs ground-truth instantaneous HR and score both strategies.

    Runs the same two matchings used by the main evaluation and scores each with
    regression + KS + Bland-Altman metrics:
      * tolerance / "disregard": nearest match within ``tolerance_ms`` (unmatched points
        dropped);
      * "closest": every GT point matched to its nearest prediction and vice versa
        (nothing dropped).
    Returns a dict with the matched arrays, the combined closest arrays, the raw
    closest-match mapping and the metric/Bland-Altman dicts, so callers can both report
    and plot the result. Used for the drop-every-second-peak ("halved") variant.
    """
    matched_gt_ihr, matched_pred_ihr, matched_gt_times, matched_pred_times = (
        match_by_timestamp_tolerance(
            gt_values=gt_ihr,
            gt_times=gt_ihr_times,
            pred_values=pred_ihr,
            pred_times=pred_ihr_times,
            tolerance_ms=tolerance_ms,
        )
    )
    disregard_metrics, ba_disregard = compute_metrics_with_optional_bland_altman(
        matched_gt_ihr, matched_pred_ihr, plot_bland_altman=False
    )
    disregard_metrics["num_matched"] = int(matched_gt_ihr.size)

    closest_matches = match_by_nearest_timestamp(
        gt_values=gt_ihr,
        gt_times=gt_ihr_times,
        pred_values=pred_ihr,
        pred_times=pred_ihr_times,
    )
    closest_gt_ihr = np.concatenate(
        [closest_matches["gt_to_pred_gt_values"], closest_matches["pred_to_gt_gt_values"]]
    )
    closest_pred_ihr = np.concatenate(
        [closest_matches["gt_to_pred_pred_values"], closest_matches["pred_to_gt_pred_values"]]
    )
    closest_gt_times = np.concatenate(
        [closest_matches["gt_to_pred_gt_times"], closest_matches["pred_to_gt_gt_times"]]
    )
    closest_pred_times = np.concatenate(
        [closest_matches["gt_to_pred_pred_times"], closest_matches["pred_to_gt_pred_times"]]
    )
    closest_metrics, ba_closest = compute_metrics_with_optional_bland_altman(
        closest_gt_ihr, closest_pred_ihr, plot_bland_altman=False
    )
    return {
        "matched_gt_ihr": matched_gt_ihr,
        "matched_pred_ihr": matched_pred_ihr,
        "matched_gt_times": matched_gt_times,
        "matched_pred_times": matched_pred_times,
        "disregard_metrics": disregard_metrics,
        "ba_disregard": ba_disregard,
        "closest_matches": closest_matches,
        "closest_gt_ihr": closest_gt_ihr,
        "closest_pred_ihr": closest_pred_ihr,
        "closest_gt_times": closest_gt_times,
        "closest_pred_times": closest_pred_times,
        "closest_metrics": closest_metrics,
        "ba_closest": ba_closest,
    }
