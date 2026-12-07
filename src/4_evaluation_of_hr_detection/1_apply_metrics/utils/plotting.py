"""Plotting utilities for heart-rate metrics and matched peaks."""

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from utils.hr_functions import HR_AGREEMENT_MAX_BPM_DIFF
from utils.hr_functions import (
    _ihr_time_and_peak_pairs_from_peak_times,
    _nearest_index,
)


def save_single_plot(ax, path):
    fig_single, ax_single = plt.subplots(figsize=(14, 5))
    ax_single.grid(True, which="major", color="0.85", linewidth=0.8)

    for line in ax.get_lines():
        ax_single.plot(
            line.get_xdata(),
            line.get_ydata(),
            label=line.get_label(),
            alpha=line.get_alpha(),
            color=line.get_color(),
            marker=line.get_marker(),
            linewidth=line.get_linewidth(),
        )

    for collection in ax.collections:
        offsets = collection.get_offsets()
        if len(offsets):
            ax_single.scatter(
                offsets[:, 0],
                offsets[:, 1],
                s=collection.get_sizes(),
                alpha=collection.get_alpha(),
            )

    ax_single.set_xlabel(ax.get_xlabel())
    ax_single.set_ylabel(ax.get_ylabel())
    _, labels = ax.get_legend_handles_labels()
    if labels:
        ax_single.legend(loc="best")

    fig_single.tight_layout()
    fig_single.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig_single)


def plot_pat_over_time(
    pat_values,
    title,
    plot_path,
    pat_times,
    gt_ihr,
    gt_ihr_times
):
    """
    Plot PAT and ground-truth instantaneous heart rate (IHR) over time.

    Parameters
    ----------
    pat_values : array-like
        PAT values in milliseconds.
    title : str
        Plot title.
    plot_path : str
        Path where the figure will be saved.
    pat_times : array-like
        Timestamps corresponding to PAT values (seconds).
    gt_ihr : array-like
        Ground-truth instantaneous heart rate values (BPM).
    gt_ihr_times : array-like
        Timestamps corresponding to GT IHR values (seconds).
    """

    # Convert inputs to numpy arrays
    pat_values = np.asarray(pat_values)
    pat_times = np.asarray(pat_times)
    gt_ihr = np.asarray(gt_ihr)
    gt_ihr_times = np.asarray(gt_ihr_times)

    # Create figure and primary axis
    fig, ax1 = plt.subplots(figsize=(14, 6))

    # Plot PAT on the left y-axis
    ax1.plot(
        pat_times,
        pat_values,
            color="tab:red",
            marker = 'o',
        linestyle="-",
        label="PAT",
        
    )

    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("PAT (ms)")
    ax1.grid(True, alpha=0.3)

    # Create secondary y-axis for instantaneous HR
    ax2 = ax1.twinx()

    ax2.plot(
        gt_ihr_times,
        gt_ihr,
    color="tab:blue",
                marker = 'o',
        linestyle="-",
        label="Ground Truth IHR",
    )

    ax2.set_ylabel("Ground Truth IHR (BPM)")

    # Add title
    ax1.set_title("PAT length over time, compared to ECG heart rate for: " + str(title))

    # Combine legends from both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="best"
    )

    # Improve layout
    fig.tight_layout()

    # Save figure
    if plot_path is not None:
        fig.savefig(plot_path, dpi=300, bbox_inches="tight")

    plt.show()

    return fig, ax1, ax2


def _mask_to_spans(
    time_grid: np.ndarray, mask: np.ndarray
) -> list[tuple[float, float]]:
    """Convert a boolean ``mask`` over ``time_grid`` into ``(start, end)`` time spans.

    Each maximal run of ``True`` samples becomes one ``(start_time, end_time)`` pair; the
    end is extended by one grid step so adjacent shaded spans tile the axis without gaps.
    """
    time_grid = np.asarray(time_grid, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if time_grid.size == 0 or mask.size == 0 or not mask.any():
        return []
    dt = float(np.median(np.diff(time_grid))) if time_grid.size >= 2 else 0.0
    spans: list[tuple[float, float]] = []
    in_run = False
    start_idx = 0
    for i, flag in enumerate(mask):
        if flag and not in_run:
            in_run = True
            start_idx = i
        elif not flag and in_run:
            in_run = False
            spans.append((float(time_grid[start_idx]), float(time_grid[i - 1] + dt)))
    if in_run:
        spans.append((float(time_grid[start_idx]), float(time_grid[-1] + dt)))
    return spans


def _shade_agreement_background(
    ax: plt.Axes,
    time_grid: np.ndarray,
    agreement_mask: np.ndarray,
    *,
    agreement_color: str = "#b6e8b6",
    background_color: str = "#e0e0e0",
) -> None:
    """Shade ``ax`` grey everywhere and light green where ``agreement_mask`` is True.

    ``time_grid`` and ``agreement_mask`` must be aligned. The green spans are drawn
    behind the data (``zorder=0``). Used by the HR-agreement plot so the signal, ECG
    and HR subplots share one green (<= threshold) / grey (else) backdrop.
    """
    ax.set_facecolor(background_color)
    for start, end in _mask_to_spans(time_grid, agreement_mask):
        ax.axvspan(start, end, facecolor=agreement_color, edgecolor="none", zorder=0)


def _save_hr_agreement_plot(
    output_path: str | Path,
    *,
    time_grid: np.ndarray,
    hr_agreement: Dict[str, object],
    pred_signal: np.ndarray,
    pred_peaks: np.ndarray,
    pred_peak_times: np.ndarray,
    pred_ihr_times: np.ndarray,
    pred_ihr: np.ndarray,
    gt_segment: np.ndarray,
    gt_peaks: np.ndarray,
    gt_peak_times: np.ndarray,
    gt_ihr_times: np.ndarray,
    gt_ihr: np.ndarray,
    max_bpm_diff: float = HR_AGREEMENT_MAX_BPM_DIFF,
    pred_color: str = "C1",
    pred_signal_label: str = "Predicted signal",
    pred_peaks_label: str = "Predicted peaks",
    pred_ihr_label: str = "Predicted HR",
    panel1_title: str = "Predicted signal",
    suptitle_note: str = "",
) -> str:
    """Save the 3-panel HR-agreement figure (predicted signal, GT ECG, compared IHR).

    The three panels share one time axis and a light-green (|Pred - GT| instantaneous
    HR <= ``max_bpm_diff`` bpm) / grey (else / HR undefined) background driven by
    ``hr_agreement['agreement_mask']`` (see compute_hr_agreement_over_time /
    _shade_agreement_background). ``suptitle_note`` is appended to the figure title and
    the predicted curves use ``pred_color`` / the given labels, so the same routine
    renders both the primary and the every-2nd-peak-dropped ("halved") variants.
    """
    time_grid = np.asarray(time_grid, dtype=float)
    pred_signal = np.asarray(pred_signal, dtype=float)
    gt_segment = np.asarray(gt_segment, dtype=float)
    pred_peaks = np.asarray(pred_peaks, dtype=int)
    gt_peaks = np.asarray(gt_peaks, dtype=int)
    agreement_mask = np.asarray(hr_agreement["agreement_mask"], dtype=bool)
    thr = float(max_bpm_diff)
    agreement_seconds = float(hr_agreement["agreement_seconds"])
    comparable_seconds = float(hr_agreement["comparable_seconds"])

    fig, axes = plt.subplots(3, 1, figsize=(14, 13), sharex=True)
    #fig.suptitle(
    #    f"HR agreement within +/-{thr:.0f} bpm{suptitle_note} "
    #    f"(green = agreement; total {agreement_seconds:.1f} s "
    #    f"of {comparable_seconds:.1f} comparable s)",
    #    fontsize=15,
    #)

    # Background-highlight legend patches – defined once, reused in all three panels.
    bg_handles = [
        Patch(facecolor="#b6e8b6", edgecolor="none", label=f"<= {thr:.0f} bpm difference between Pred & GT"),
        Patch(facecolor="#e0e0e0", edgecolor="none", label=f"> {thr:.0f} bpm difference between Pred & GT"),
    ]
    _spacer = Patch(facecolor="none", edgecolor="none", label="")

    def _add_bg_legend(ax: "plt.Axes") -> None:
        """Append bg_handles to ax's legend, always on the second line (ncol=2).

        Line handles fill row 1; if there is an odd number the row is padded with an
        invisible spacer so the two coloring patches always start together on row 2.
        """
        lh, ll = ax.get_legend_handles_labels()
        if len(lh) % 2 == 1:
            lh = lh + [_spacer]
            ll = ll + [""]
        ax.legend(
            lh + bg_handles,
            ll + [h.get_label() for h in bg_handles],
            loc="upper right",
            ncol=2,
        )

    # 1) Predicted signal with detected peaks
    _shade_agreement_background(axes[0], time_grid, agreement_mask)
    axes[0].grid(True, which='major', color='0.85', linewidth=0.8)
    axes[0].plot(time_grid, pred_signal, color=pred_color, alpha=0.85, label=pred_signal_label)
    if pred_peaks.size > 0:
        axes[0].scatter(pred_peak_times, pred_signal[pred_peaks], s=22, color=pred_color, edgecolors="black", linewidths=0.4)#, label=pred_peaks_label)
    axes[0].set_ylabel("Amplitude (arbitrary units)")
    _add_bg_legend(axes[0])

    # 2) Ground-truth ECG with detected peaks
    _shade_agreement_background(axes[1], time_grid, agreement_mask)
    axes[1].grid(True, which='major', color='0.85', linewidth=0.8)
    axes[1].plot(time_grid, gt_segment, color="C0", alpha=0.85, label="Ground truth (ECG)")
    if gt_peaks.size > 0:
        axes[1].scatter(gt_peak_times, gt_segment[gt_peaks], s=22, color="C0", edgecolors="black", linewidths=0.4)#, label="GT peaks")
    axes[1].set_ylabel("Amplitude (arbitrary units)")
    _add_bg_legend(axes[1])

    # 3) Compared instantaneous heart rates
    _shade_agreement_background(axes[2], time_grid, agreement_mask)
    axes[2].grid(True, which='major', color='0.85', linewidth=0.8)
    axes[2].plot(gt_ihr_times, gt_ihr, color="C0", alpha=0.8, marker="o", label="Ground truth instanteous HR")
    axes[2].plot(pred_ihr_times, pred_ihr, color=pred_color, alpha=0.8, marker="o", label=pred_ihr_label)
    #axes[2].set_title(f"Instantaneous HR (green where |Pred - GT| <= {thr:.0f} bpm)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("HR (bpm)")
    _add_bg_legend(axes[2])
    axes[2].grid(alpha=0.2)

    plt.tight_layout()
    output_path = Path(output_path)
    print(f"[metric_pipeline] Saving HR-agreement plot to: {output_path}")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Individual panel saves – each is a standalone figure that includes
    # the same background shading and bg_handles legend entries.
    # ------------------------------------------------------------------
    def _draw_signal(ax_i: "plt.Axes") -> None:
        ax_i.plot(time_grid, pred_signal, color=pred_color, alpha=0.85, label=pred_signal_label)
        if pred_peaks.size > 0:
            ax_i.scatter(pred_peak_times, pred_signal[pred_peaks], s=22, color=pred_color,
                         edgecolors="black", linewidths=0.4)

    def _draw_gt(ax_i: "plt.Axes") -> None:
        ax_i.plot(time_grid, gt_segment, color="C0", alpha=0.85, label="Ground truth (ECG)")
        if gt_peaks.size > 0:
            ax_i.scatter(gt_peak_times, gt_segment[gt_peaks], s=22, color="C0",
                         edgecolors="black", linewidths=0.4)

    def _draw_ihr(ax_i: "plt.Axes") -> None:
        ax_i.plot(gt_ihr_times, gt_ihr, color="C0", alpha=0.8, marker="o", label="Ground truth HR")
        ax_i.plot(pred_ihr_times, pred_ihr, color=pred_color, alpha=0.8, marker="o", label=pred_ihr_label)
        ax_i.set_xlabel("Time (s)")
        ax_i.grid(alpha=0.2)

    for suffix, draw_fn, ylabel in [
        ("signal", _draw_signal, "Amplitude (arbitrary units)"),
        ("gt",     _draw_gt,     "Amplitude (arbitrary units)"),
        ("ihr",    _draw_ihr,    "HR (bpm)"),
    ]:
        fig_i, ax_i = plt.subplots(1, 1, figsize=(14, 5))
        _shade_agreement_background(ax_i, time_grid, agreement_mask)
        ax_i.grid(True, which="major", color="0.85", linewidth=0.8)
        draw_fn(ax_i)
        ax_i.set_ylabel(ylabel)
        _add_bg_legend(ax_i)
        ind_path = output_path.parent / f"{output_path.stem}_{suffix}{output_path.suffix}"
        plt.tight_layout()
        print(f"[metric_pipeline] Saving individual panel to: {ind_path}")
        plt.savefig(ind_path, dpi=150, bbox_inches="tight")
        plt.close(fig_i)

    return str(output_path)


def plot_matched_peak_pairs(
    *,
    gt_time: np.ndarray,
    gt_signal: np.ndarray,
    gt_peaks: np.ndarray,
    gt_peak_times: np.ndarray,
    pred_time: np.ndarray,
    pred_signal: np.ndarray,
    pred_peaks: np.ndarray,
    pred_peak_times: np.ndarray,
    gt_ihr_times: np.ndarray,
    pred_ihr_times: np.ndarray,
    matched_gt_ihr_times: np.ndarray,
    matched_pred_ihr_times: np.ndarray,
    title: str,
) -> None:
    """Visualize which *detected peaks* contribute to matched peak-to-peak (IHR) pairs.

    The peak-to-peak metrics are computed on instantaneous-HR points (midpoints between
    consecutive peaks). This plot highlights the peaks that form those matched intervals.
    """
    gt_time = np.asarray(gt_time, dtype=float)
    gt_signal = np.asarray(gt_signal, dtype=float)
    pred_time = np.asarray(pred_time, dtype=float)
    pred_signal = np.asarray(pred_signal, dtype=float)
    gt_peaks = np.asarray(gt_peaks, dtype=int)
    pred_peaks = np.asarray(pred_peaks, dtype=int)

    if gt_peaks.size == 0 or pred_peaks.size == 0:
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(gt_time, gt_signal, alpha=0.8, label="Ground truth")
        ax.plot(pred_time, pred_signal, alpha=0.8, label="Predicted (resampled)")
        ax.set_title(title + " (no peaks detected)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.legend()
        plt.tight_layout()
        plt.show()
        return

    gt_interval_times, gt_left, gt_right = _ihr_time_and_peak_pairs_from_peak_times(gt_peak_times)
    pred_interval_times, pred_left, pred_right = _ihr_time_and_peak_pairs_from_peak_times(pred_peak_times)

    gt_matched_peak_mask = np.zeros(gt_peak_times.shape[0], dtype=bool)
    pred_matched_peak_mask = np.zeros(pred_peak_times.shape[0], dtype=bool)

    if gt_interval_times.size > 0 and pred_interval_times.size > 0:
        for t_gt, t_pred in zip(np.asarray(matched_gt_ihr_times, dtype=float), np.asarray(matched_pred_ihr_times, dtype=float)):
            i_gt = _nearest_index(gt_interval_times, float(t_gt))
            i_pred = _nearest_index(pred_interval_times, float(t_pred))

            gt_matched_peak_mask[gt_left[i_gt]] = True
            gt_matched_peak_mask[gt_right[i_gt]] = True
            pred_matched_peak_mask[pred_left[i_pred]] = True
            pred_matched_peak_mask[pred_right[i_pred]] = True

    fig, ax = plt.subplots(figsize=(12, 5))
    gt_line = ax.plot(gt_time, gt_signal, alpha=0.75, label="Ground truth")[0]
    pred_line = ax.plot(pred_time, pred_signal, alpha=0.75, label="Predicted (resampled)")[0]

    # all peaks
    ax.scatter(gt_peak_times, gt_signal[gt_peaks], s=20, color=gt_line.get_color(), alpha=0.55, label="GT peaks")
    ax.scatter(pred_peak_times, pred_signal[pred_peaks], s=20, color=pred_line.get_color(), alpha=0.55, label="Pred peaks")

    # matched peaks (peaks that form matched intervals)
    if gt_matched_peak_mask.any():
        ax.scatter(
            gt_peak_times[gt_matched_peak_mask],
            gt_signal[gt_peaks[gt_matched_peak_mask]],
            s=55,
            facecolors="none",
            edgecolors=gt_line.get_color(),
            linewidths=1.5,
            label="GT peaks used in matched pairs",
        )
    if pred_matched_peak_mask.any():
        ax.scatter(
            pred_peak_times[pred_matched_peak_mask],
            pred_signal[pred_peaks[pred_matched_peak_mask]],
            s=55,
            facecolors="none",
            edgecolors=pred_line.get_color(),
            linewidths=1.5,
            label="Pred peaks used in matched pairs",
        )

    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="best")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()
