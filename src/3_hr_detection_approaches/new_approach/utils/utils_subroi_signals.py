"""Functionality:

Computes, filters, and plots sub-ROI signals and selects the best signal for HR
estimation.

Usage:
    Called by the new-approach pipeline after ROI pixel data has been divided into
    the configured sub-ROI grid.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch, find_peaks

from src.hr_detection_approaches.reimplementations.yang_et_al.utils.utils_post_processing import (
    apply_butterworth_bandpass_filter,
)



def compute_subroi_means(frame_values_list: list[np.ndarray], coords_per_frame: list[np.ndarray], n_frames: int, n_cells: int, SUBROI_GRID_ROWS: int, SUBROI_GRID_COLS: int) -> np.ndarray:
        subroi_means = np.full((n_frames, n_cells), np.nan, dtype=float)
        for frame_idx in range(n_frames):
            coords = coords_per_frame[frame_idx]
            values = np.asarray(frame_values_list[frame_idx], dtype=float)
            if coords.shape[0] == 0 or values.size == 0:
                continue
            xs = coords[:, 0]
            ys = coords[:, 1]
            x_min, x_max = int(xs.min()), int(xs.max())
            y_min, y_max = int(ys.min()), int(ys.max())
            x_span = max(x_max - x_min + 1, 1)
            y_span = max(y_max - y_min + 1, 1)
            col_idx = np.clip(((xs - x_min) * SUBROI_GRID_COLS) // x_span, 0, SUBROI_GRID_COLS - 1)
            row_idx = np.clip(((ys - y_min) * SUBROI_GRID_ROWS) // y_span, 0, SUBROI_GRID_ROWS - 1)
            cell_idx = row_idx * SUBROI_GRID_COLS + col_idx

            finite = np.isfinite(values)
            sums = np.zeros(n_cells, dtype=float)
            counts = np.zeros(n_cells, dtype=float)
            np.add.at(sums, cell_idx, np.where(finite, np.nan_to_num(values, nan=0.0), 0.0))
            np.add.at(counts, cell_idx, finite.astype(float))
            with np.errstate(divide="ignore", invalid="ignore"):
                subroi_means[frame_idx, :] = np.where(counts > 0, sums / np.maximum(counts, 1.0), np.nan)
        return subroi_means


def plot_subroi_means(n_cells: int, subroi_means: np.ndarray, time_axis: np.ndarray, label: str, roi_dir: str, prefix: str, SUBROI_GRID_ROWS: int, SUBROI_GRID_COLS: int) -> None:
    cmap = plt.get_cmap("tab10")

    fig, axes = plt.subplots(
            SUBROI_GRID_ROWS,
            SUBROI_GRID_COLS,
            figsize=(4.0 * SUBROI_GRID_COLS, 2.6 * SUBROI_GRID_ROWS),
            sharex=True,
            squeeze=False,
        )
    for cell in range(n_cells):
            row = cell // SUBROI_GRID_COLS
            col = cell % SUBROI_GRID_COLS
            ax = axes[row][col]
            ax.plot(time_axis, subroi_means[:, cell], color=cmap(cell % 10), linewidth=1.2)
            ax.set_title(f"sub-ROI r{row}c{col}", fontsize=9)
            ax.grid(alpha=0.25)
            if row == SUBROI_GRID_ROWS - 1:
                ax.set_xlabel("Time (s)")
            if col == 0:
                ax.set_ylabel("Temperature")
    fig.suptitle(f"{label} sub-ROI mean signals ({SUBROI_GRID_ROWS}x{SUBROI_GRID_COLS} grid)")
    fig.tight_layout()
    fig.savefig(roi_dir / f"{prefix}_subrois.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def interpolate_small_gaps(signal, max_gap_frames):
    signal = signal.astype(float).copy()

    n = len(signal)
    valid = np.isfinite(signal)

    if valid.sum() < 2:
        return signal

    i = 0
    while i < n:
        if valid[i]:
            i += 1
            continue

        start = i
        while i < n and not valid[i]:
            i += 1
        end = i

        gap_len = end - start

        # only interpolate internal gaps
        if (
            gap_len <= max_gap_frames
            and start > 0
            and end < n
            and valid[start - 1]
            and valid[end]
        ):
            signal[start:end] = np.interp(
                np.arange(start, end),
                [start - 1, end],
                [signal[start - 1], signal[end]],
            )

    return signal


def plot_subroi_psds(
    subroi_means,
    fs,
    fmin=0.0,
    fmax=None,
    nperseg=None,
    roi_dir=None,
    prefix="",
):
    """
    Plot PSDs of all subROI signals.

    Parameters
    ----------
    subroi_means : ndarray, shape (n_frames, n_cells)
        One column per subROI.
    fs : float
        Sampling frequency (video frame rate).
    fmin, fmax : float
        Frequency limits for display.
    nperseg : int or None
        Welch segment length. If None, chosen automatically.
    """

    n_frames, n_cells = subroi_means.shape

    if nperseg is None:
        nperseg = min(256, n_frames)

    cmap = plt.get_cmap("tab20")

    fig, ax = plt.subplots(figsize=(10, 6))

    for cell in range(n_cells):

        signal = subroi_means[:, cell]

        valid = np.isfinite(signal)

        # skip signals with insufficient data
        if valid.sum() < nperseg:
            continue

        sig = signal[valid]

        freqs, psd = welch(
            sig,
            fs=fs,
            nperseg=min(nperseg, len(sig)),
            detrend="constant",
        )

        color = cmap(cell % 20)

        ax.plot(
            freqs,
            psd,
            color=color,
            linewidth=1.0,
            alpha=0.8,
            label=f"ROI {cell}",
        )

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD")
    ax.set_title("SubROI Power Spectral Densities")

    if fmax is not None:
        ax.set_xlim(fmin, fmax)
    else:
        ax.set_xlim(fmin, fs / 2)

    ax.grid(True, alpha=0.3)

    # Comment out if too many subROIs
    if n_cells <= 20:
        ax.legend(fontsize=8, ncol=2)

    plt.tight_layout()
    #save plot

    fig.savefig(roi_dir / f"{prefix}_psds.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def bandpass_subroi_means(
    subroi_means,
    fs,
    lowcut,
    highcut,
    order,
    max_gap_frames=5,
    max_missing_fraction=0.2,
):
    filtered = np.full_like(subroi_means, np.nan, dtype=float)

    for cell in range(subroi_means.shape[1]):
        signal = subroi_means[:, cell]

        # Interpolate only small gaps
        signal_interp = interpolate_small_gaps(
            signal,
            max_gap_frames=max_gap_frames,
        )

        remaining_missing = np.mean(~np.isfinite(signal_interp))

        # Reject signal if too much missing data remains
        if remaining_missing > max_missing_fraction:
            continue

        valid = np.isfinite(signal_interp)

        # Need enough valid samples for filtering
        if valid.sum() < 3 * (order + 1):
            continue

        filtered_signal = apply_butterworth_bandpass_filter(
            signal_interp[valid][:, np.newaxis],
            lowcut=lowcut,
            highcut=highcut,
            fs=fs,
            order=order,
        ).squeeze()

        filtered[valid, cell] = filtered_signal

    return filtered


def _normalize_01(values):
    """Min-max normalise a 1D array to [0, 1], ignoring NaNs.

    NaNs stay NaN; a constant (zero-range) set of finite values maps to 0.5 so no
    sub-ROI is unfairly favoured when a criterion happens to be identical everywhere.
    """
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    out = np.full_like(values, np.nan)
    if finite.sum() == 0:
        return out
    vmin = float(np.min(values[finite]))
    vmax = float(np.max(values[finite]))
    if vmax - vmin <= 0:
        out[finite] = 0.5
    else:
        out[finite] = (values[finite] - vmin) / (vmax - vmin)
    return out


def compute_hr_band_power_ratios(subroi_signals, fs, hr_band=(0.7, 3.0)):
    """HR-band power / total power for each sub-ROI (NaN where unusable).

    Used by the combined selector without recomputing the PSD metrics.
    """
    n_subrois = subroi_signals.shape[1]
    band_power_ratios = np.full(n_subrois, np.nan)
    for i in range(n_subrois):
        signal = subroi_signals[:, i].astype(float)
        finite = np.isfinite(signal)
        # Skip sub-ROIs that are entirely empty or still have residual NaNs (long
        # gaps the small-gap interpolation in the bandpass step left behind).
        if finite.sum() < 2 or not finite.all():
            continue
        freqs, psd = welch(signal, fs=fs)
        total_power = np.trapz(psd, freqs)
        hr_mask = (freqs >= hr_band[0]) & (freqs <= hr_band[1])
        hr_power = np.trapz(psd[hr_mask], freqs[hr_mask])
        if total_power > 0:
            band_power_ratios[i] = hr_power / total_power
    return band_power_ratios


def compute_peak_clarity_scores(subroi_signals, fs, hr_band=(0.7, 3.0)):
    """Compute a peak-clarity score for each sub-ROI signal, based on the shape of the autocorrelation and the presence of extra peaks in the signal. NaN where
unusable.
    """
    n_subrois = subroi_signals.shape[1]
    clarity = np.full(n_subrois, np.nan)
    periodicity = np.full(n_subrois, np.nan)
    ripple = np.full(n_subrois, np.nan)

    for i in range(n_subrois):
        signal = subroi_signals[:, i].astype(float)
        finite = np.isfinite(signal)
        # Need enough finite, gap-free samples to judge peak shape reliably.
        if finite.sum() < 8 or not finite.all():
            continue
        sig = signal - np.mean(signal)
        std = float(np.std(sig))
        if std <= 0:
            continue
        sig = sig / std
        n = sig.size

        # (1) Autocorrelation periodicity at the HR period.
        autocorr = np.correlate(sig, sig, mode="full")[n - 1:]
        autocorr = autocorr / autocorr[0]
        lo_lag = max(1, int(np.floor(fs / hr_band[1])))
        hi_lag = min(n - 1, int(np.ceil(fs / hr_band[0])))
        if hi_lag > lo_lag:
            periodicity[i] = float(np.clip(np.max(autocorr[lo_lag:hi_lag + 1]), 0.0, 1.0))

        # (2) Ripple / extra-peak penalty: count ALL local maxima (any tiny ripple
        #     counts) and compare to the number of beats expected from the dominant
        #     HR-band frequency.
        local_maxima, _ = find_peaks(sig)
        freqs, psd = welch(sig, fs=fs)
        band = (freqs >= hr_band[0]) & (freqs <= hr_band[1])
        if local_maxima.size > 0 and np.any(band):
            f_dom = float(freqs[band][int(np.argmax(psd[band]))])
            expected_beats = f_dom * (n / fs)
            if expected_beats > 0:
                ripple[i] = float(np.clip(expected_beats / local_maxima.size, 0.0, 1.0))

        parts = [v for v in (periodicity[i], ripple[i]) if np.isfinite(v)]
        if parts:
            clarity[i] = float(np.mean(parts))

    return clarity, {"periodicity": periodicity, "ripple": ripple}


def select_best_subroi(
    subroi_signals,
    fs,
    hr_band=(0.7, 3.0),
    weight_band_power=0.5,
    weight_peak_clarity=0.5,
    min_peak_clarity=None,
):
    """Select the best sub-ROI from the HR-band power and/or a peak-clarity score.

    The two (normalised) criteria are weighted and combined. A criterion with a
    zero weight is ignored entirely -- including its NaNs -- so e.g.
    ``weight_peak_clarity=0`` gives a purely SQI-based selection in which a strong
    sub-ROI is never dropped just because its peak-clarity score is undefined.

    Parameters
    ----------
    subroi_signals : array, shape (T, N)
        One signal per sub-ROI (already bandpassed).
    fs : float
        Sampling frequency in Hz.
    hr_band : tuple(float, float)
        Heart-rate band in Hz.
    weight_band_power, weight_peak_clarity : float
        Relative weights of the two (normalised) criteria (their sum must be > 0).
        Set ``weight_peak_clarity=0`` for an HR-band-only (SQI) selection, or
        ``weight_band_power=0`` for a peak-clarity-only selection.
    min_peak_clarity : float or None
        Optional hard threshold on the raw peak-clarity score in [0, 1]; applied
        only when peak clarity carries weight.

    Returns
    -------
    best_idx : int
    scores : dict[str, ndarray]
        Per-sub-ROI 'band_power_ratio', 'peak_clarity', 'periodicity', 'ripple',
        'band_power_norm', 'peak_clarity_norm' and 'combined' (NaN where unusable).
    """
    band_power_ratio = compute_hr_band_power_ratios(subroi_signals, fs, hr_band)
    peak_clarity, clarity_parts = compute_peak_clarity_scores(subroi_signals, fs, hr_band)

    weight_band_power = float(weight_band_power)
    weight_peak_clarity = float(weight_peak_clarity)
    weight_sum = weight_band_power + weight_peak_clarity
    if weight_sum <= 0:
        raise ValueError("weight_band_power + weight_peak_clarity must be > 0.")
    use_band_power = weight_band_power > 0
    use_peak_clarity = weight_peak_clarity > 0

    # A sub-ROI is usable only if every criterion that actually carries weight is finite
    # for it. A zero-weight criterion is ignored entirely (including its NaNs), so e.g.
    # an SQI-only selection (weight_peak_clarity == 0) never drops a strong sub-ROI just
    # because its peak-clarity score happens to be undefined.
    usable = np.ones(subroi_signals.shape[1], dtype=bool)
    if use_band_power:
        usable &= np.isfinite(band_power_ratio)
    if use_peak_clarity:
        usable &= np.isfinite(peak_clarity)
    if not np.any(usable):
        raise ValueError(
            "No usable sub-ROI signal for selection: every sub-ROI is empty, "
            "has residual NaNs, or has no measurable peaks. Try a coarser SUBROI_GRID, "
            "or relax max_gap_frames / max_missing_fraction in bandpass_subroi_means."
        )

    # Optional hard gate: only keep sub-ROIs with sufficiently clear peaks (applies only
    # when peak clarity is actually considered).
    candidate = usable.copy()
    if use_peak_clarity and min_peak_clarity is not None:
        gated = candidate & (peak_clarity >= float(min_peak_clarity))
        if np.any(gated):
            candidate = gated
        else:
            print(
                f"[select_best_subroi] No sub-ROI reaches min_peak_clarity="
                f"{min_peak_clarity}; ignoring the gate and ranking all usable sub-ROIs."
            )

    # Normalise each criterion across the candidate sub-ROIs, then combine. Only the
    # weighted criteria contribute; an unweighted criterion is left out so its NaNs can
    # neither influence nor invalidate the combined score.
    bp_norm = _normalize_01(np.where(candidate, band_power_ratio, np.nan))
    pc_norm = _normalize_01(np.where(candidate, peak_clarity, np.nan))

    combined = np.full(subroi_signals.shape[1], np.nan)
    if use_band_power and use_peak_clarity:
        valid = np.isfinite(bp_norm) & np.isfinite(pc_norm)
        combined[valid] = (
            weight_band_power * bp_norm[valid] + weight_peak_clarity * pc_norm[valid]
        ) / weight_sum
    elif use_band_power:
        combined = np.where(np.isfinite(bp_norm), bp_norm, np.nan)
    else:  # peak clarity only
        combined = np.where(np.isfinite(pc_norm), pc_norm, np.nan)

    best_idx = int(np.nanargmax(combined))
    print(
        f"Selected sub-ROI {best_idx}: combined={combined[best_idx]:.3f} "
        f"(HR-band power ratio={band_power_ratio[best_idx]:.3f}, "
        f"peak clarity={peak_clarity[best_idx]:.3f})"
    )

    scores = {
        "band_power_ratio": band_power_ratio,
        "peak_clarity": peak_clarity,
        "periodicity": clarity_parts["periodicity"],
        "ripple": clarity_parts["ripple"],
        "band_power_norm": bp_norm,
        "peak_clarity_norm": pc_norm,
        "combined": combined,
    }
    return best_idx, scores
