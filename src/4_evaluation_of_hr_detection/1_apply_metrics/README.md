# Metric pipeline

`metric_pipeline.py` evaluates predicted heart-rate signals against ECG ground
truth. It:

- Finds `.npz` recordings under `saved_results`, with filters for approach,
  camera, participant, and ROI.
- Resamples predicted signals to the ground-truth sampling rate and detects
  predicted and ECG peaks (using `find_peaks` or `staple` for ECG).
- Computes mean and instantaneous heart rate, peak-matching/F1 and PAT results,
  statistical error metrics, Bland-Altman statistics, and heart-rate agreement.
- Evaluates an additional variant with every second predicted peak removed; a
  time-shuffled signal baseline can also be enabled.
- Saves per-recording JSON summaries and diagnostic plots, and appends aggregate
  results to `saved_results/all_npz_metrics.csv`.

The evaluation settings are in the script's `__main__` block, see comments in main about their meaning. 
**Please adapt them to your settings.**
The `utils/`
folder contains reusable helpers for filtering, signal and heart-rate metrics,
peak matching, plotting, CSV handling, random signals, and STAPLE peak detection.
