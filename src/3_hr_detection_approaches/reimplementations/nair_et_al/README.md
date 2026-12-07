# Implementation of Nair et al. 

Implementation of the heart rate detection from the following paper:
K. S. Nair and S. Sarath, "Illumination Invariant Non-Invasive Heart Rate And Blood Pressure Estimation From Facial Thermal Images using Deep Learning," 2021 12th International Conference on Computing Communication and Networking Technologies (ICCCNT), Kharagpur, India, 2021, pp. 1-7, doi: 10.1109/ICCCNT51525.2021.9579621. keywords: {Heart rate;Deep learning;Patient monitoring;Estimation;Lighting;Skin;Biomedical monitoring;Photoplethysmogram;ECG;FCN;Thermal Image;Heart Rate;Blood Pressure;Deep Learning},

Please note that this is a reimplementation based on the information given in the paper.
It might differ from the original implementation.

# Run
1. Set `batch.pipelines` to `[nair]` and configure Nair settings in `scripts/run_batch_config.yaml`.
2. Run the unified batch runner with `python scripts/run_batch.py`.

The numbered image below illustrates facial landmark indices used when defining
landmark-based regions with dlib:

![Numbered facial landmarks](./landmark_numbering.png)

Pipeline settings and recording paths are supplied through the batch configuration
and generated per-recording settings. The entry script contains its own Usage details.
