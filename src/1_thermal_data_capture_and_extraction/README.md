# Thermal data capture and extraction

This folder contains camera-specific workflows for capturing thermal data and
preparing it for analysis or visual review.

## Workflows

- [Lepton 3.5 capture and extraction](./lepton_3_5_capture_and_extraction_steps/README.md)
  covers timestamped `.gray` capture, missing-frame interpolation and FPS
  estimation, telemetry inspection, and video visualization. It also includes
  supplementary live-viewing and video-editing tools.
- [VarioCam and ImageIR extraction](./vario_and_imageir_extraction_steps/README.md)
  covers InfraTec VarioCam HiRes 640 and ImageIR 8300 (MWIR) recordings, from
  exported `.asc` thermal data to frame inspection and video/NumPy-stack
  visualization.

Each workflow's README describes its processing steps; individual files contain
their own usage and configuration details.
