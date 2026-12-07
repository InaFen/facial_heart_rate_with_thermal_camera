# Implementation of Yang et al.

Implementation of the graph-based respiration and heart-rate estimation method from:
Yang C, Hu M, Zhai G, Zhang XP. Graph-Based Denoising for Respiration and Heart Rate
Estimation During Sleep in Thermal Video. IEEE Internet Things J. 2022;9(17).
doi:10.1109/JIOT.2022.3150147

This is a reimplementation based on the information given in the paper and may differ
from the original implementation.

## Run

1. Set `batch.pipelines` to `[yang]` and configure the Yang settings and recording
   paths in `scripts/run_batch_config.yaml`.
2. Run the unified batch runner with `python scripts/run_batch.py`.

The batch runner prepares a per-recording configuration and launches the Yang pipeline.
