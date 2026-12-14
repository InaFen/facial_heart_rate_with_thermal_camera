# New heart-rate detection approach

This folder contains two ordered stages for the novel thermal-camera heart-rate
detection. **Complete the camera hardware noise analysis before running the
heart-rate pipeline.**
**The batch runner does not run the camera hardware noise analysis automatically as its results have to be manually evaluated before running the batch runner.**<br>

Please find information about the overall goal and pipeline overview in the [main README.](../../README.md)

## Structure

### 1. Camera hardware noise analysis

`1_camera_hardware_noise_analysis/noise_analysis.py` measures temporal and
spatial noise, evaluates spatial smoothing, and creates diagnostic plots about a thermal recording. Its input recordings and analysis options
are configured in `main()`; update the paths there for your data. Results are
written under `saved_results/noise_analysis_plots`.<br>
The goal is to get information about the hardware noise of the specific camera.<br>
**For this, please record a blackbody with your thermal camera and use the recording as an input of this pipeline.** <br>
Adapt then the noise settings in `scripts/run_batch_config.yaml` according to the specific camera's hardware noise.

### 2. Heart-rate detection

`2_hr_detection_based_on_camera_hardware_noise/` contains the main pipeline:

- `main_new_approach.py` coordinates ROI extraction, sub-ROI signal selection,
  heart-rate estimation, optional ground-truth comparison, and result saving.
- `pipelines/get_roi_data.py` coordinates ROI detection and pixel-data
  extraction. `main_new_approach.py` (and the Nair et al. and Yang et al. reimplementations) run this pipeline, it supports classical thermal video ROI extraction and a novel ROI extraction. 
- `utils/` contains ROI helpers, frame loading and sorting, signal processing,
  visualization, ground-truth, and water-experiment utilities.

## Required workflow

1. From the repository root, configure the recording paths in
   `1_camera_hardware_noise_analysis/noise_analysis.py` and run:

   ```bash
   python3 src/3_hr_detection_approaches/new_approach/1_camera_hardware_noise_analysis/noise_analysis.py
   ```

   Review the generated analysis output before continuing.
2. Configure the heart-rate batch and recording settings in
   `scripts/run_batch_config.yaml`, then run:

   ```bash
   python3 scripts/run_batch.py
   ```