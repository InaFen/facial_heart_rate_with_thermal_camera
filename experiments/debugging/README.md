# Debugging and experiments

This folder contains standalone experiments and camera-specific debugging tools.
They are for investigation and testing, not part of the production pipeline.

## Standalone scripts

- [analyze_random_noise.py](./analyze_random_noise.py) simulates heartbeat and
  noise across thermal pixels, then compares single-pixel and averaged signals.
- [first_interpolation_time.py](./first_interpolation_time.py) finds the first
  interpolated `.gray` frame and reports its index and, when FPS is known, time.
- [generate_artificial_ecg.py](./generate_artificial_ecg.py) generates and
  plots a synthetic ECG signal with QRS complexes, and saves it as an NPZ file.
- [heart_rate_ground_truth.py](./heart_rate_ground_truth.py) reads an OpenSignals
  NPZ file, detects beats, calculates heart rate, and plots the signal and
  results.
- [save_thermal_frames.py](./save_thermal_frames.py) records timestamped frames
  from a thermal camera and analyzes frame timing and FPS.
- [test_camera.py](./test_camera.py) checks a camera's live OpenCV feed; press
  `q` to exit.
- [cut_video.py](./cut_video.py) writes a selected time interval from a video.

## FLIR A300 analysis

The [cameras/flir_a300_data_analysis/](./cameras/flir_a300_data_analysis/)
folder contains an experimental workflow for FLIR A300 thermal CSV recordings:

- `pipeline.py` coordinates frame/ROI selection, sub-ROI analysis, and optional
  ground-truth comparison.
- `utils_data_extraction.py` reads thermal CSV frames and creates ROI data and
  videos.
- `utils_roi_data.py` calculates and plots mean temperature within an ROI.
- `utils_subrois.py` creates and evaluates candidate sub-ROIs.
- `pixel_amount_per_frame.py` analyzes per-frame pixel counts and temperatures.

Many scripts have paths, camera devices, or analysis settings defined in the
file. Review and adjust them for your data before running.
