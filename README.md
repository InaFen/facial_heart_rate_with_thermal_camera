# Facial Heart-Rate Estimation with a Thermal Camera

**This project analyses the applicability of the heart rate detection based on temperature changes in facial vessels.** 

It includes every step needed for this investigation:
- Thermal-camera data acquisition, to get the facial videos with a thermal camera.
- Novel facial ROI detection method, that to the best of our knowledge outperforms current ROI detection methods for thermal cameras.
- Heart rate detection approaches: Reimplementation of two successful papers, and a novel approach that focuses specifically on removing a specific thermal camera's hardware noise.
- ECG ground-truth handling
- Evaluation of heart rate estimation

## Workflow

### 1. Data acquisition
For Lepton 3.5 capture and extraction, follow the
[Lepton workflow](src/1_thermal_data_capture_and_extraction/lepton_3_5_capture_and_extraction_steps/README.md).

The [thermal data capture and extraction overview](src/1_thermal_data_capture_and_extraction/README.md)
also links to the VarioCam and ImageIR workflows.

### 2. ROI and heart rate detection
This repo has the following three heart rate detection approaches, all run the ROI detection automatically as part of their pipeline:

- **New approach**: Own, novel approach which focuses on separating the individual camera's hardware noise from the heart rate signal. 

Overview of own approach:
<p align="center">
  <img src="docs/images/new_approach.png" width="800">
</p>

- **Nair et al.**: Reimplementation of 
> Nair KS, Sarath S.
> Illumination Invariant Non-Invasive Heart Rate And
> Blood Pressure Estimation From Facial Thermal Images using Deep Learn-
> ing. 2021 12th Int Conf Comput Commun Netw Technol (ICCCNT). 2021.
> doi:10.1109/ICCCNT51525.2021.9579621.

- **Yang et al.**: Reimplementation of 
> Yang C, Hu M, Zhai G, Zhang XP. Graph-Based Denoising for Respiration and
> Heart Rate Estimation During Sleep in Thermal Video. IEEE Internet Things J.
> 2022;9(17). doi:10.1109/JIOT.2022.3150147.

Run the approaches with [scripts/run_batch.py](scripts/run_batch.py), configured
through [scripts/run_batch_config.yaml](scripts/run_batch_config.yaml).

Before running the new approach, perform and review its
[camera hardware noise analysis](src/3_hr_detection_approaches/new_approach/1_camera_hardware_noise_analysis/noise_analysis.py).
See the [new approach README](src/3_hr_detection_approaches/new_approach/README.md)
for the required order and configuration details.

See the [heart-rate approaches overview](src/3_hr_detection_approaches/README.md)
and the individual approach READMEs for more information.

### 3. ECG ground-truth extraction and alignment

See the [ground-truth preprocessing README](src/2_ground_truth_preprocessing/README.md)
for instructions on preparing and reviewing ECG ground-truth signals.

### 4. Evaluation

Run [metric_pipeline.py](src/4_evaluation_of_hr_detection/1_apply_metrics/metric_pipeline.py)
to compare predictions with ground truth. See its
[README](src/4_evaluation_of_hr_detection/1_apply_metrics/README.md) for details.


## Requirements

See [requirements.txt](requirements.txt).