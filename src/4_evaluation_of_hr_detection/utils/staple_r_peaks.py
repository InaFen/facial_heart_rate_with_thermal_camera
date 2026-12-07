"""STAPLE-based R-peak detection for ECG ground-truth signals.

This module provides a *consensus* R-peak detector that combines several
well-known QRS detectors using the STAPLE (Simultaneous Truth And Performance
Level Estimation) Dice-weighted iterative voting scheme. It is meant as a more
robust alternative to a single ``scipy.signal.find_peaks`` call when locating the
R-peaks of an ECG ground-truth signal.

Background
----------
The consensus algorithm is a faithful port of the MATLAB implementation in
``external/staple-main`` (Kashif, Jonas & Deserno, "Deterioration of R-wave
detection in pathology and noise: a comprehensive analysis using Simultaneous
Truth and Performance Level Estimation", IEEE TBME 2017). There, several R-wave
detectors each contribute a binary "segmentation" of the signal (a 1 at every
sample they consider an R-peak) and the estimated ground truth is obtained by
iterating two steps until the per-detector weights converge:

  * E-step:  ``estimated_gt`` = global weighted majority vote of the binary
             segmentations (a sample is foreground if the summed weight of the
             detectors marking it reaches half of the total weight).
  * M-step:  ``weight_i``     = Dice(segmentation_i, estimated_gt).

The three small MATLAB helpers ``stapleSegmentation.m``,
``globalWeightedVotingOfBinary.m`` and ``segmentationDice.m`` are ported here as
:func:`staple_segmentation`, :func:`_global_weighted_voting_of_binary` and
:func:`_segmentation_dice`.

Individual detectors
--------------------
The MATLAB project runs nine bespoke MATLAB detectors. Re-implementing all nine
faithfully in Python would be large and error-prone, so instead the individual
detectors are provided by the lightweight, validated ``py-ecg-detectors``
package (import name ``ecgdetectors``), whose only dependencies (numpy / scipy /
pywt) are already part of this project. The default detector set
(:data:`DEFAULT_DETECTOR_METHODS`) covers the same algorithm families used by the
MATLAB project: Pan-Tompkins, Hamilton, Christov, Engelse-Zeelenberg (Engzee),
stationary-wavelet-transform (SWT) and the Elgendi two-moving-average detector.
Any detector that fails for a given signal/sampling-rate is simply skipped so the
consensus always uses whatever detectors succeeded.

Handling localisation jitter
----------------------------
Different detectors localise the same R-peak a few samples apart. If their marks
were kept as single samples the sample-level Dice overlap (and the majority vote)
would be almost zero, so each detector's marks are first widened by a small
tolerance window (``tolerance_s``) before voting. After the consensus binary mask
is obtained, every consensus region is collapsed back to a single sample — the
sample of maximum signal amplitude inside the region — giving one clean R-peak
per heartbeat. (This assumes upward-pointing R-peaks, matching the convention of
``scipy.signal.find_peaks``; invert the signal upstream if your ECG is flipped.)

Public API
----------
:func:`detect_r_peaks_staple` returns ``(peaks, peak_times)`` exactly like
``src.approaches.yang_et_al.utils_ground_truth.detect_peaks_in_signal``, so it is
a drop-in replacement for ground-truth peak detection.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Detector method names (attributes of ``ecgdetectors.Detectors``) used by
# default. These mirror the algorithm families of the MATLAB STAPLE project and
# deliberately exclude ``wqrs_detector`` (incompatible with numpy >= 2.0) and
# ``matched_filter_detector`` (needs a sampling-rate-specific template file).
DEFAULT_DETECTOR_METHODS: Tuple[str, ...] = (
    "pan_tompkins_detector",
    "hamilton_detector",
    "christov_detector",
    "engzee_detector",
    "swt_detector",
    "two_average_detector",
)


# ---------------------------------------------------------------------------
# STAPLE consensus (faithful port of external/staple-main/libs/ECG_STAPLE/STAPLE)
# ---------------------------------------------------------------------------
def _segmentation_dice(segmentation_i: np.ndarray, segmentation_j: np.ndarray) -> float:
    """Dice coefficient between two binary segmentations.

    Port of ``segmentationDice.m``::

        dice = 2 * |A & B| / (|A| + |B|)

    Returns 0.0 when both segmentations are empty (defined to avoid 0/0).
    """
    a = np.asarray(segmentation_i) != 0
    b = np.asarray(segmentation_j) != 0
    n_a = int(a.sum())
    n_b = int(b.sum())
    denom = n_a + n_b
    if denom == 0:
        return 0.0
    intersection = int(np.logical_and(a, b).sum())
    return 2.0 * intersection / denom


def _global_weighted_voting_of_binary(
    segmentation_matrix: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Per-sample global weighted majority vote.

    Port of ``globalWeightedVotingOfBinary.m``: a sample is labelled foreground
    when the summed weight of the segmentations marking it reaches half of the
    total weight (``weightCounter >= sum(weights) / 2``).

    Parameters
    ----------
    segmentation_matrix : ndarray, shape (n_segmentations, length)
        Stack of binary segmentations (one row per detector).
    weights : ndarray, shape (n_segmentations,)
        Current weight of each segmentation.

    Returns
    -------
    ndarray of int8, shape (length,)
        The estimated foreground (1) / background (0) labelling.
    """
    weights = np.asarray(weights, dtype=float)
    total_weight = float(weights.sum())
    length = segmentation_matrix.shape[1]
    if total_weight <= 0.0:
        # Degenerate: no detector carries any weight -> no foreground.
        return np.zeros(length, dtype=np.int8)
    weight_counter = weights @ segmentation_matrix.astype(float)
    threshold = total_weight / 2.0
    return (weight_counter >= threshold).astype(np.int8)


def staple_segmentation(
    segmentations: Sequence[np.ndarray],
    initial_weights: Optional[Sequence[float]] = None,
    max_iter: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate a consensus labelling from binary segmentations via STAPLE.

    Faithful port of ``stapleSegmentation.m`` using the global Dice-weighted
    voting variant: alternate the expectation step (weighted majority vote) and
    the maximization step (per-segmentation Dice against the current estimate)
    until the weights stop changing.

    Parameters
    ----------
    segmentations : sequence of 1-D binary arrays (all the same length)
        One binary segmentation per detector.
    initial_weights : sequence of float, optional
        Initial per-segmentation weights. Defaults to all-ones (STAPLE default).
    max_iter : int
        Safety cap on the number of E/M iterations.

    Returns
    -------
    (estimated_gt, weights)
        ``estimated_gt`` is the int8 consensus labelling (shape ``(length,)``);
        ``weights`` are the converged per-segmentation Dice weights.
    """
    segs = [np.asarray(s).astype(np.int8).ravel() for s in segmentations]
    n_seg = len(segs)
    if n_seg == 0:
        raise ValueError("staple_segmentation requires at least one segmentation.")
    lengths = {s.size for s in segs}
    if len(lengths) != 1:
        raise ValueError(f"All segmentations must have the same length, got {sorted(lengths)}.")
    length = segs[0].size
    segmentation_matrix = np.vstack(segs)  # (n_seg, length)

    if initial_weights is None:
        weights = np.ones(n_seg, dtype=float)
    else:
        weights = np.asarray(initial_weights, dtype=float).copy()
        if weights.size != n_seg:
            raise ValueError(
                f"initial_weights has {weights.size} entries but there are {n_seg} segmentations."
            )

    old_weights = np.full(n_seg, np.nan, dtype=float)
    estimated_gt = np.zeros(length, dtype=np.int8)

    iteration = 0
    while not np.array_equal(old_weights, weights) and iteration < max_iter:
        iteration += 1

        # Expectation step: estimate the ground truth with the current weights.
        estimated_gt = _global_weighted_voting_of_binary(segmentation_matrix, weights)

        # Stop if the estimate collapsed to empty after the first iteration
        # (mirrors the MATLAB convergence guard).
        if iteration > 1 and int(estimated_gt.sum()) == 0:
            break

        # Maximization step: update each weight to its Dice with the estimate.
        old_weights = weights.copy()
        weights = np.array(
            [_segmentation_dice(segmentation_matrix[i], estimated_gt) for i in range(n_seg)],
            dtype=float,
        )

    return estimated_gt, weights


# ---------------------------------------------------------------------------
# Helpers: binary segmentations from peaks, and consensus regions -> peaks
# ---------------------------------------------------------------------------
def _binary_from_peaks(peaks: Iterable[int], length: int, half_width: int) -> np.ndarray:
    """Build a binary segmentation, widening every peak by ``half_width`` samples.

    Widening is what makes the sample-level STAPLE voting meaningful: detectors
    that localise the same beat a few samples apart then overlap.
    """
    segmentation = np.zeros(length, dtype=np.int8)
    half_width = max(0, int(half_width))
    for raw_peak in peaks:
        peak = int(raw_peak)
        if peak < 0 or peak >= length:
            continue
        low = max(0, peak - half_width)
        high = min(length, peak + half_width + 1)
        segmentation[low:high] = 1
    return segmentation


def _consensus_regions_to_peaks(
    signal: np.ndarray, consensus: np.ndarray, min_distance_samples: int
) -> np.ndarray:
    """Collapse each consensus region to its peak (max-amplitude) sample.

    Contiguous runs of 1 in ``consensus`` are each reduced to the single sample
    of maximum ``signal`` amplitude. Peaks closer than ``min_distance_samples``
    are then merged, keeping the higher-amplitude one (a refractory-period guard).
    """
    consensus = np.asarray(consensus).astype(bool)
    signal = np.asarray(signal, dtype=float)
    if not consensus.any():
        return np.array([], dtype=int)

    # Locate rising (0->1) and falling (1->0) edges of the consensus mask.
    padded = np.concatenate(([0], consensus.astype(np.int8), [0]))
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)  # exclusive end index into ``signal``

    peaks: List[int] = []
    for start, end in zip(starts, ends):
        local_index = int(np.argmax(signal[start:end]))
        peaks.append(start + local_index)
    peaks_arr = np.array(sorted(peaks), dtype=int)

    # Enforce a minimum spacing between consecutive peaks.
    if min_distance_samples > 1 and peaks_arr.size > 1:
        kept: List[int] = [int(peaks_arr[0])]
        for peak in peaks_arr[1:]:
            peak = int(peak)
            if peak - kept[-1] < min_distance_samples:
                if signal[peak] > signal[kept[-1]]:
                    kept[-1] = peak
            else:
                kept.append(peak)
        peaks_arr = np.array(kept, dtype=int)

    return peaks_arr


# ---------------------------------------------------------------------------
# Detector runner
# ---------------------------------------------------------------------------
def run_ecg_detectors(
    signal: np.ndarray,
    fs: float,
    detectors: Optional[Sequence[str]] = None,
) -> Dict[str, Optional[np.ndarray]]:
    """Run several QRS detectors and return each one's R-peak sample indices.

    Uses the ``py-ecg-detectors`` package. Detectors that raise (e.g. because of
    a sampling-rate-specific requirement) are caught and stored as ``None`` so the
    caller can simply ignore them.

    Returns
    -------
    dict mapping detector method name -> ndarray of int sample indices (sorted,
    unique, in-range) or ``None`` if that detector failed.
    """
    try:
        from ecgdetectors import Detectors
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError(
            "STAPLE R-peak detection requires the 'py-ecg-detectors' package "
            "(import name 'ecgdetectors'). Install it with "
            "`pip install py-ecg-detectors`."
        ) from exc

    if detectors is None:
        detectors = DEFAULT_DETECTOR_METHODS

    detector_obj = Detectors(float(fs))
    signal = np.asarray(signal, dtype=float).ravel()
    length = signal.size

    results: Dict[str, Optional[np.ndarray]] = {}
    for name in detectors:
        method = getattr(detector_obj, name, None)
        if method is None:
            print(f"[staple_r_peaks] Unknown detector '{name}'; skipping.")
            results[name] = None
            continue
        try:
            raw_peaks = method(signal)
            peaks = np.asarray(list(raw_peaks), dtype=int)
            peaks = peaks[(peaks >= 0) & (peaks < length)]
            results[name] = np.unique(peaks)
        except Exception as exc:  # noqa: BLE001 - tolerate any detector failure
            print(
                f"[staple_r_peaks] Detector '{name}' failed: "
                f"{type(exc).__name__}: {exc}; skipping."
            )
            results[name] = None
    return results


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def detect_r_peaks_staple(
    signal: np.ndarray,
    fs: float,
    tolerance_s: float = 0.05,
    min_distance_s: float = 0.3,
    detectors: Optional[Sequence[str]] = None,
    initial_weights: Optional[Sequence[float]] = None,
    return_details: bool = False,
):
    """Detect ECG R-peaks via the STAPLE consensus of several QRS detectors.

    Drop-in replacement for
    ``src.approaches.yang_et_al.utils_ground_truth.detect_peaks_in_signal``:
    returns ``(peaks, peak_times)`` where ``peaks`` are sample indices into
    ``signal`` and ``peak_times = peaks / fs`` (seconds relative to the signal
    start).

    Parameters
    ----------
    signal : array-like
        The (1-D) ECG ground-truth signal. R-peaks are assumed to point upward.
    fs : float
        Sampling frequency in Hz.
    tolerance_s : float
        Half-width (in seconds) by which each detector's marks are widened before
        voting, accommodating cross-detector localisation jitter. Default 50 ms.
    min_distance_s : float
        Minimum spacing between consecutive consensus R-peaks (refractory guard).
    detectors : sequence of str, optional
        ``ecgdetectors.Detectors`` method names to combine. Defaults to
        :data:`DEFAULT_DETECTOR_METHODS`.
    initial_weights : sequence of float, optional
        Initial STAPLE weights (one per *successful* detector, in the order the
        detectors are listed). Defaults to all-ones.
    return_details : bool
        If True, also return a dict with intermediate information (per-detector
        peaks, consensus mask, converged weights) for debugging/plotting.

    Returns
    -------
    (peaks, peak_times)  or  (peaks, peak_times, details) if ``return_details``.
    """
    signal = np.asarray(signal, dtype=float).ravel()
    length = signal.size
    empty_int = np.array([], dtype=int)
    empty_float = np.array([], dtype=float)

    if length == 0:
        if return_details:
            return empty_int, empty_float, {"detector_peaks": {}, "consensus": empty_int, "weights": empty_float}
        return empty_int, empty_float

    per_detector = run_ecg_detectors(signal, fs, detectors=detectors)
    # Keep detectors that succeeded and found at least one peak.
    valid_names = [name for name, peaks in per_detector.items() if peaks is not None and peaks.size > 0]

    if len(valid_names) == 0:
        raise RuntimeError(
            "STAPLE R-peak detection: no ECG detector produced any peaks for this "
            "signal. Check the signal/sampling rate or choose a different "
            "gt_peak_method."
        )

    half_width = max(1, int(round(float(tolerance_s) * float(fs))))
    segmentations = [_binary_from_peaks(per_detector[name], length, half_width) for name in valid_names]

    if len(segmentations) == 1:
        # A single detector: its (widened) marks are the consensus directly.
        consensus = segmentations[0]
        weights = np.array([1.0], dtype=float)
    else:
        consensus, weights = staple_segmentation(segmentations, initial_weights=initial_weights)

    min_distance_samples = max(1, int(round(float(min_distance_s) * float(fs))))
    peaks = _consensus_regions_to_peaks(signal, consensus, min_distance_samples)
    peak_times = peaks.astype(float) / float(fs)

    if return_details:
        details = {
            "detector_names": valid_names,
            "detector_peaks": {name: per_detector[name] for name in valid_names},
            "consensus": consensus,
            "weights": weights,
            "tolerance_samples": half_width,
            "min_distance_samples": min_distance_samples,
        }
        return peaks, peak_times, details

    return peaks, peak_times


if __name__ == "__main__":
    # Tiny self-test on a synthetic ECG-like signal.
    _fs = 250.0
    _T = 20.0
    _n = int(_T * _fs)
    _t = np.arange(_n) / _fs
    _rr = 60.0 / 72.0
    _ecg = 0.1 * np.sin(2 * np.pi * 0.3 * _t)
    for _bt in np.arange(1.0, _T, _rr):
        _idx = int(_bt * _fs)
        _w = int(0.015 * _fs)
        for _k in range(-_w, _w + 1):
            _j = _idx + _k
            if 0 <= _j < _n:
                _ecg[_j] += np.exp(-(_k**2) / (2 * (_w / 2.5) ** 2))
    _ecg += 0.02 * np.random.RandomState(0).randn(_n)

    _peaks, _peak_times = detect_r_peaks_staple(_ecg, _fs)
    print(f"STAPLE detected {_peaks.size} R-peaks; first times (s): {_peak_times[:5]}")
    if _peak_times.size > 1:
        _hr = 60.0 / np.diff(_peak_times)
        print(f"mean HR ~ {np.mean(_hr):.1f} bpm")
