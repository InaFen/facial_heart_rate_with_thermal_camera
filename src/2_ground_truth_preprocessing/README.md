# Ground-truth preprocessing

This folder contains the steps for preparing and reviewing ECG ground-truth signals
recorded with OpenSignals.
Expects that a OpenSignals button is used and pressed at the start of the thermal video recording to mark the beginning of the signal.


## Workflow overview

1. **Prepare the ground-truth signal.** `offset_detection_and_saving_ground_truth.py`
   reads the OpenSignals text recording and its button channel, converts the ECG
   values from microvolts to millivolts, plots both channels, and saves the signal
   and sampling rate in an NPZ file.
2. **Review the saved signal.** `visualize_ground_truth_npy.py` loads an NPY or NPZ
   file, reports available signal metadata, and saves a waveform plot. When a
   sampling rate is available, the plot uses time in seconds; otherwise, it uses
   sample indices.

Each script contains its own usage and configuration details.
