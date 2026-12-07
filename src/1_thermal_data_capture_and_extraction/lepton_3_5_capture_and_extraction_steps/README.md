# Lepton 3.5 capture and extraction

Use the raw `.gray` frames for temperature analysis. The generated video is primarily
for visual review and ROI selection.

## 1. Capture timestamped `.gray` frames

Capture Lepton Y16 frames with camera timestamps for later timing analysis.
Compile and run `capture_lepton_timestamps.c`.

See the file for instructions on how to run it.

## 2. Interpolate missing frames and estimate FPS

The camera shuttering of the Lepton 3.5 can cause missing frames. To interpolate these
frames and get a consistent frame rate (FPS), run `get_consistent_fps_for_gray_images.py`.

See the file for instructions on how to run it.

## 3. Generate a thermal video

Combine the processed `.gray` frames into a video for visual review by running
`thermal_video_generator.py`.

See the file for instructions on how to run it.

## Additional tools

- `read_lepton_telemetry.c` decodes telemetry fields from a `.gray` frame. See the
  file for compilation and usage instructions; verify telemetry interpretations
  against the Lepton engineering documentation.
- `additional_steps/live_camera_display.py` displays a live camera feed.
- `additional_steps/live_thermal_viewer.py` displays new `.gray` frames from a directory.
- `additional_steps/cut_video.py` extracts a time segment from a video.

See each file for instructions on how to use it.
