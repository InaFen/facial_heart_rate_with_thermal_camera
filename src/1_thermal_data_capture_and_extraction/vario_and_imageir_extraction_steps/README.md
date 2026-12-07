# VarioCam and ImageIR extraction

This workflow is intended for data captured with InfraTec's VarioCam head HiRes 640
or ImageIR 8300 (MWIR). Recordings are acquired with the InfraTec software and then
processed as `.asc` thermal data.

## Workflow overview

1. **Acquire a radiometric recording.** Capture the measurement with the InfraTec
   software and export the thermal data.
2. **Inspect an exported frame.** `data_extraction_mwir.py` reads an `.asc` file,
   extracts its temperature values, and displays the frame as a thermal image.
3. **Create a sequence visualization.** `create_thermal_video.py` turns a sequence
   of `.asc` frames or an existing thermal `.npy` stack into a video. For `.asc`
   input, it can also save the frames as a NumPy stack.

The scripts contain their own configuration and usage details.
