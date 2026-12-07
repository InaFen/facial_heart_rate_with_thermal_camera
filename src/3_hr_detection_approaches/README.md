# Heart-rate detection approaches

This folder contains the project's thermal-video heart-rate pipelines and research
reimplementations.

## Approaches

- [New approach](./new_approach/) is the project's main pipeline. For more information see [Repo overview](../../README.md).
- [Research reimplementations](./reimplementations/) contains implementations of the
  methods by Nair et al. and Yang et al. See the [Nair overview](./reimplementations/nair_et_al/README.md)
  and [Yang overview](./reimplementations/yang_et_al/README.md) for their respective
  processing stages.

## Processing overview

1. Provide thermal frames and optional ECG ground truth through the per-recording
   pipeline configuration.
2. Detect or select facial regions, then extract temperature signals from the selected
   ROIs.
3. Filter and analyze the ROI signals to estimate heart rate; optionally evaluate the
   estimates against ground truth.
4. Save the configured predictions, intermediate signals, and diagnostic plots.

# Run
1. Configure settings in `scripts/run_batch_config.yaml`.
2. Run the unified batch runner with `python scripts/run_batch.py`.
