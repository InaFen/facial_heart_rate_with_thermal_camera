
"""Functionality:

Detects or loads facial ROI masks from thermal recordings and extracts pixel-level
temperature signals for each ROI.

Usage:
    Called by the new, Nair, and Yang pipelines. It accepts per-recording settings
    through the shared ``Config`` object.
"""

import os
import cv2
import numpy as np
from src.hr_detection_approaches.shared.config import Config
from src.hr_detection_approaches.new_approach.utils.utils_landmark_detection import (
    apply_facemesh_to_thermal_video,
    apply_roi_masks_to_video,
    plot_roi_mean_signals,
    apply_roi_masks_to_gray_frames,
    apply_roi_masks_to_asc_frames,
    plot_roi_temperature_means,
    create_manual_roi_mask_log_from_gray_frames,
    create_manual_roi_mask_log_from_asc_frames,
    create_manual_roi_mask_log_from_npy_frames,
    _parse_asc_file,
    _asc_to_kelvin_x100,
    load_gray_frame,
    write_roi_tracked_video_from_gray_frames,
    split_manual_roi_into_subrois
)
from src.hr_detection_approaches.reimplementations.nair_et_al.utils.utils_landmark_detection import (
    apply_dlib_to_thermal_video,
)
from src.hr_detection_approaches.new_approach.utils.utils_gray_files import sort_grayfiles_with_interpolations
from src.hr_detection_approaches.new_approach.utils.utils_roi import (
    apply_roi_masks_to_npy_frames,
    get_roi_landmarks_options,
    is_forehead_roi,
    select_roi_landmarks,
    write_roi_tracked_video_from_npy_frames,
)
from src.hr_detection_approaches.reimplementations.yang_et_al.utils.utils_face_tracking import track_face


def get_roi_data_pipeline(configs: Config, roi_detection_method: str = 'facemesh', extract_from_video_instead_of_gray_files: bool = False) -> tuple:
    """
    Extract ROI data from thermal video and gray frames (raw data).
    ROI can be defined via manual user input (drawing on first frame) or via facemesh-based landmark detection.
    The ROI masks are applied to either the video frames or the original gray frames to extract pixel data for each ROI over time.

    Parameters:
    - configs: Config object containing all necessary paths and parameters
    - roi_detection_method: Method to use for ROI detection ('dlib', 'facemesh', or 'tracker')
    - extract_from_video_instead_of_gray_files: If True, applies ROI masks to video, else applies to gray frames (default: False)
    
    Returns:
        Tuple of (roi_pixel_data, roi_pixel_log) where:
        - roi_pixel_data: The extracted pixel intensity data
        - roi_pixel_log: The detected pixel locations per ROI per frame
    """
    
    # Limit processing to specific timespan if specified in configs
    start_frame = None
    end_frame = None
    limit_to_timespan = configs.timespan_signal_to_look_at is not None
    if limit_to_timespan:
        start_time, end_time = configs.timespan_signal_to_look_at
        start_frame = int(start_time * configs.fps)
        end_frame = int(end_time * configs.fps)

    # Check if path_gray_frames is a .npy file (precomputed numeric frame stack from ASC)
    gray_frames_path_is_npy = os.path.isfile(configs.path_gray_frames) and configs.path_gray_frames.endswith('.npy')
    npy_frames_full = None
    npy_frames_slice = None
    if gray_frames_path_is_npy:
        print(f"[ROI Pipeline] Loading precomputed numeric frame stack from: {configs.path_gray_frames}")
        npy_frames_full = np.load(configs.path_gray_frames, allow_pickle=False)
        if npy_frames_full.ndim != 3:
            raise ValueError(f"Expected 3D frame stack from {configs.path_gray_frames}, got shape {npy_frames_full.shape}")
        num_frames = npy_frames_full.shape[0]
        if limit_to_timespan:
            if end_frame is None:
                end_frame = num_frames
            npy_frames_slice = npy_frames_full[start_frame:end_frame]
        else:
            npy_frames_slice = npy_frames_full
        del npy_frames_full
        print(f"[ROI Pipeline] Using frames {start_frame or 0} to {end_frame or num_frames} from NPY stack (shape: {npy_frames_slice.shape})")

    ##########
    # Get ROI (manual ROI with user input or facemesh-based ROI)
    ##########

    # If manual ROI is enabled, user draws ROI on first frame and it is applied to all frames
    # Check if we need to split a single manual ROI into sub-ROIs based on configs
    split_single_manual_roi = (
        configs.manual_roi_enabled
        and configs.manual_roi_split_enabled
        and len(configs.manual_roi_names) == 1
    )
    if configs.manual_roi_enabled:
        if not os.path.isfile(configs.path_pixels_log) or configs.overwrite_existing_files:
            # Directory to persist the manual-selection overlay images (like the
            # other saved plots). Provided by the batch runner via env; falls back
            # to the run directory.
            manual_overlay_dir = (
                os.environ.get("MANUAL_ROI_SELECTION_SAVE_DIR")
                or os.path.dirname(configs.path_video_tracked_face)
                or configs.path_gray_frames
            )

            def _overlay_path_for(name: str):
                return (
                    os.path.join(manual_overlay_dir, f"manual_roi_selection_{name}.png")
                    if manual_overlay_dir else None
                )

            roi_mask_logs = []
            if gray_frames_path_is_npy:
                # Draw on the first frame of the (timespan-sliced) numeric stack.
                # The same mask is reused for every frame of the slice, matching
                # the length expected by apply_roi_masks_to_npy_frames.
                for i, roi_name in enumerate(configs.manual_roi_names):
                    roi_mask_logs.append(create_manual_roi_mask_log_from_npy_frames(
                        frame_stack=npy_frames_slice,
                        roi_name=roi_name,
                        display_title=f"Draw ROI '{roi_name}' (press ENTER to confirm)",
                        mode=configs.manual_roi_modes[i] if i < len(configs.manual_roi_modes) else configs.manual_roi_modes[0],
                        frame_index=0,
                        mask_load_path=configs.manual_roi_mask_load_paths[i] if i < len(configs.manual_roi_mask_load_paths) else None,
                        mask_save_path=configs.manual_roi_mask_save_paths[i] if i < len(configs.manual_roi_mask_save_paths) else None,
                        use_colormap=configs.manual_roi_selection_colormap,
                        selection_overlay_save_path=_overlay_path_for(roi_name),
                    ))
            else:
                frame_index = 0
                if configs.timespan_signal_to_look_at is not None:
                    start_time, _ = configs.timespan_signal_to_look_at
                    frame_index = int(start_time * configs.fps)

                files_in_dir = [
                    f for f in os.listdir(configs.path_gray_frames)
                    if os.path.isfile(os.path.join(configs.path_gray_frames, f))
                ]
                if not files_in_dir:
                    raise ValueError(f"No files found in {configs.path_gray_frames}")

                sample_ext = os.path.splitext(files_in_dir[0])[1].lower()

                for i, roi_name in enumerate(configs.manual_roi_names):
                    if sample_ext == ".asc":
                        roi_mask_logs.append(create_manual_roi_mask_log_from_asc_frames(
                            asc_dir=configs.path_gray_frames,
                            roi_name=roi_name,
                            display_title=f"Draw ROI '{roi_name}' (press ENTER to confirm)",
                            mode=configs.manual_roi_modes[i] if i < len(configs.manual_roi_modes) else configs.manual_roi_modes[0],
                            frame_index=frame_index,
                            mask_load_path=configs.manual_roi_mask_load_paths[i] if i < len(configs.manual_roi_mask_load_paths) else None,
                            mask_save_path=configs.manual_roi_mask_save_paths[i] if i < len(configs.manual_roi_mask_save_paths) else None,
                            use_colormap=configs.manual_roi_selection_colormap,
                            unit=configs.asc_unit,
                            selection_overlay_save_path=_overlay_path_for(roi_name),
                        ))
                    else:
                        roi_mask_logs.append(create_manual_roi_mask_log_from_gray_frames(
                            gray_dir=configs.path_gray_frames,
                            roi_name=roi_name,
                            display_title=f"Draw ROI '{roi_name}' (press ENTER to confirm)",
                            mode=configs.manual_roi_modes[i] if i < len(configs.manual_roi_modes) else configs.manual_roi_modes[0],
                            frame_index=frame_index,
                            mask_load_path=configs.manual_roi_mask_load_paths[i] if i < len(configs.manual_roi_mask_load_paths) else None,
                            mask_save_path=configs.manual_roi_mask_save_paths[i] if i < len(configs.manual_roi_mask_save_paths) else None,
                            use_colormap=configs.manual_roi_selection_colormap,
                            selection_overlay_save_path=_overlay_path_for(roi_name),
                        ))
            # Merge masks for each frame into a single dict per frame
            roi_pixel_log = []
            for frame_idx in range(len(roi_mask_logs[0])):
                frame_dict = {}
                for roi_idx, roi_name in enumerate(configs.manual_roi_names):
                    frame_entry = roi_mask_logs[roi_idx][frame_idx]
                    for key, value in frame_entry.items():
                        frame_dict[key] = value
                roi_pixel_log.append(frame_dict)
            os.makedirs(os.path.dirname(configs.path_pixels_log), exist_ok=True)
            np.save(configs.path_pixels_log, roi_pixel_log, allow_pickle=True)
        else:
            roi_pixel_log = np.load(configs.path_pixels_log, allow_pickle=True)

        # Split single manual ROI into sub-ROIs if enabled in configs
        if split_single_manual_roi:
            first_frame = roi_pixel_log[0] if len(roi_pixel_log) > 0 else {}
            if configs.manual_roi_names[0] in first_frame:
                grid_rows, grid_cols = configs.manual_roi_subroi_grid
                roi_pixel_log, _ = split_manual_roi_into_subrois(
                    roi_pixel_log=roi_pixel_log,
                    roi_name=configs.manual_roi_names[0],
                    grid_rows=grid_rows,
                    grid_cols=grid_cols,
                )
    
    # If manual ROI not enabled, use facemesh-based ROI detection: 
    # detects landmarks on thermal video, applies ROI mask then on gray frames (so raw data)
    else:
        if not os.path.isfile(configs.path_pixels_log) or configs.overwrite_existing_files:
            # Determine flip flag from environment: batch runners set FLIP_UPSIDE_DOWN
            flip_env = os.environ.get("FLIP_UPSIDE_DOWN", "0").strip().lower()
            flip_flag = flip_env in ("1", "true", "yes")
            block_size = int(os.environ.get("TRACK_FACE_BLOCK_SIZE", "21"))
            adapt_center = float(os.environ.get("TRACK_FACE_ADAPT_CENTER", "0.1"))
            adapt_center_horizontal = float(os.environ.get("TRACK_FACE_ADAPT_CENTER_HORIZONTAL", "0.0"))
            # Horizontal-only widening of the tracker ROI (e.g. wider for the lepton
            # camera so the whole face is captured); 1.0 keeps the square ROI.
            width_scale = float(os.environ.get("TRACK_FACE_WIDTH_SCALE", "1.0"))
            use_rescaling_env = os.environ.get("TRACK_FACE_USE_RESCALING", "1").strip().lower()
            use_rescaling = use_rescaling_env in ("1", "true", "yes")

            if roi_detection_method == "tracker":
                roi_pixel_log = track_face(
                    in_path=configs.path_video,
                    out_path=configs.path_video_tracked_face,
                    fps=configs.fps,
                    block_size=block_size,
                    adapt_center=adapt_center,
                    adapt_center_horizontal=adapt_center_horizontal,
                    width_scale=width_scale,
                    use_rescaling=use_rescaling,
                    flip_upside_down=flip_flag,
                    start_frame=start_frame if limit_to_timespan else 0,
                    end_frame=end_frame if limit_to_timespan else None,
                    show_display=False
                )
            elif roi_detection_method == "dlib":
                print("Use Dlib-based landmark detection for ROI definition (instead of Facemesh).")
                roi_pixel_log = apply_dlib_to_thermal_video(
                    video_path=configs.path_video,
                    path_save_video_with_landmarks=configs.path_video_facemesh,
                    upsample=0,
                    resize_frame=False,
                    fps=configs.fps,
                    show_display=False,
                    start_frame=start_frame if limit_to_timespan else 0,
                    end_frame=end_frame if limit_to_timespan else None,
                    flip_upside_down=flip_flag,
                )
            else: # Standard method is facemesh-based
                # Build ROI landmarks to pass to facemesh: select the requested
                # ROIs (configs.used_rois) from the shared roi_landmarks_options
                # file (merged with any inline config definitions).
                if getattr(configs, 'used_rois', None):
                    roi_options = get_roi_landmarks_options(configs)
                    roi_landmarks_selected = select_roi_landmarks(configs.used_rois, roi_options)
                    if not roi_landmarks_selected:
                        raise ValueError(
                            "No valid ROIs selected from 'used_rois'. Ensure 'used_rois' names exist in 'roi_landmarks_options'."
                        )
                else:
                    raise ValueError(
                        "No ROI definitions found in config. Please provide 'used_rois' and a 'roi_landmarks_options' file/mapping."
                    )

                roi_pixel_log = apply_facemesh_to_thermal_video(
                    input_path=configs.path_video,
                    output_path=configs.path_video_facemesh,
                    roi_landmarks=roi_landmarks_selected,
                    fps=configs.fps,
                    use_ema=configs.use_ema,
                    ema_alpha=configs.ema_alpha,
                    start_frame=start_frame if limit_to_timespan else 0,
                    end_frame=end_frame if limit_to_timespan else None,
                    flip_upside_down=flip_flag,
                )
            os.makedirs(os.path.dirname(configs.path_pixels_log), exist_ok=True)
            np.save(configs.path_pixels_log, roi_pixel_log, allow_pickle=True)
        else:
            roi_pixel_log = np.load(configs.path_pixels_log, allow_pickle=True)

    ##########
    # Extract ROI pixel data
    ##########

    # Extract ROI pixel data from video instead of gray frames
    if extract_from_video_instead_of_gray_files:
        if (
            not os.path.isfile(configs.path_roi_pixel_data)
            or configs.overwrite_existing_files
            or split_single_manual_roi
        ):
            roi_pixel_data = apply_roi_masks_to_video(
                video_path=configs.path_video,
                roi_mask_log=roi_pixel_log,
                output_path=configs.path_video_thermal_with_roi_masks,
                fps=configs.fps,
                start_frame=start_frame if limit_to_timespan else 0,
                end_frame=end_frame if limit_to_timespan else None,
            )
            os.makedirs(os.path.dirname(configs.path_roi_pixel_data), exist_ok=True)
            np.save(configs.path_roi_pixel_data, roi_pixel_data, allow_pickle=True)
        else:
            roi_pixel_data = np.load(configs.path_roi_pixel_data, allow_pickle=True)
    
    # Extract ROI pixel data from gray or asc frames
    else:
        if (
            not os.path.isfile(configs.path_roi_pixel_data)
            or configs.overwrite_existing_files
            or split_single_manual_roi # Each ROI is treated as a sub-ROI so ROIs need to be defined accordingly in config
        ):
            # The Lepton frames are recorded upside down (and flipped for detection),
            # so the forehead points downward in the raw frames used for extraction.
            # In that case grow the forehead ROI downward instead of upward.
            camera_name_env = (os.environ.get("CAMERA_NAME", "") or "").strip().lower()
            flip_for_extraction = os.environ.get("FLIP_UPSIDE_DOWN", "0").strip().lower() in ("1", "true", "yes")
            extend_forehead_downward = ("lepton" in camera_name_env) or flip_for_extraction
            # Handle .npy precomputed frame stack
            if gray_frames_path_is_npy:
                print(f"[ROI Pipeline] Extracting ROI data from NPY frame stack...")
                # Pass roi_landmarks to enable forehead upward extension
                roi_landmarks_for_extraction = None
                if not configs.manual_roi_enabled and getattr(configs, 'used_rois', None):
                    roi_options = get_roi_landmarks_options(configs)
                    roi_landmarks_for_extraction = select_roi_landmarks(
                        configs.used_rois, roi_options, strict=False
                    )
                    print(f"[ROI Pipeline] Built roi_landmarks_for_extraction: {list(roi_landmarks_for_extraction.keys())}")
                else:
                    print(f"[ROI Pipeline] Skipping roi_landmarks (manual_roi_enabled={configs.manual_roi_enabled}, used_rois={getattr(configs, 'used_rois', None)})")
                
                roi_pixel_data = apply_roi_masks_to_npy_frames(
                    frame_stack=npy_frames_slice,
                    roi_mask_log=roi_pixel_log,
                    roi_landmarks=roi_landmarks_for_extraction,
                    extend_forehead_downward=extend_forehead_downward,
                )
            else:
                # Handle directory of ASC or gray files
                files_in_dir = [f for f in os.listdir(configs.path_gray_frames) if os.path.isfile(os.path.join(configs.path_gray_frames, f))]
                if not files_in_dir:
                    raise ValueError(f"No files found in {configs.path_gray_frames}")

                sample_ext = os.path.splitext(files_in_dir[0])[1].lower()
                # extract from asc files
                if sample_ext == ".asc":
                    asc_paths = sorted(
                        [os.path.join(configs.path_gray_frames, f) for f in files_in_dir if f.lower().endswith(".asc")]
                    )
                    roi_pixel_data = apply_roi_masks_to_asc_frames(
                        asc_paths=asc_paths,
                        roi_mask_log=roi_pixel_log,
                        unit=configs.asc_unit,
                    )
                else:
                # extract from gray files
                    # Build roi_landmarks for gray frame extraction to enable forehead upward extension
                    roi_landmarks_for_gray = None
                    if not configs.manual_roi_enabled and getattr(configs, 'used_rois', None):
                        roi_options = get_roi_landmarks_options(configs)
                        roi_landmarks_for_gray = select_roi_landmarks(
                            configs.used_rois, roi_options, strict=False
                        )
                        print(f"[ROI Pipeline] Built roi_landmarks_for_gray: {list(roi_landmarks_for_gray.keys())}")
                    else:
                        print(f"[ROI Pipeline] Skipping roi_landmarks for gray (manual_roi_enabled={configs.manual_roi_enabled}, used_rois={getattr(configs, 'used_rois', None)})")
                    
                    roi_pixel_data = apply_roi_masks_to_gray_frames(
                        gray_dir=configs.path_gray_frames,
                        roi_mask_log=roi_pixel_log,
                        output_npz=None,
                        start_frame=start_frame if limit_to_timespan else 0,
                        end_frame=end_frame if limit_to_timespan else None,
                        roi_landmarks=roi_landmarks_for_gray,
                        extend_forehead_downward=extend_forehead_downward,
                    )
            os.makedirs(os.path.dirname(configs.path_roi_pixel_data), exist_ok=True)
            np.save(configs.path_roi_pixel_data, roi_pixel_data, allow_pickle=True)
        else:
            roi_pixel_data = np.load(configs.path_roi_pixel_data, allow_pickle=True)

    # Preserve the ORIGINAL (pre-extension) mediapipe ROI coordinates for forehead
    # ROIs before roi_pixel_log gets overwritten with the extended mask below.
    # This allows visualization code to draw the ROI as it was originally detected,
    # without the upward/downward forehead extension applied.
    if (not extract_from_video_instead_of_gray_files and roi_pixel_data and
        isinstance(roi_pixel_data, list) and len(roi_pixel_data) > 0 and
        getattr(configs, 'used_rois', None) and any(is_forehead_roi(rn) for rn in configs.used_rois)):
        for frame_idx, frame_data in enumerate(roi_pixel_data):
            if frame_idx < len(roi_pixel_log):
                for roi_name in list(roi_pixel_log[frame_idx].keys()):
                    if is_forehead_roi(roi_name) and roi_name in frame_data:
                        original_mask = roi_pixel_log[frame_idx][roi_name]
                        ys, xs = np.where(original_mask > 0)
                        frame_data[roi_name]["coords_original"] = list(
                            zip(xs.tolist(), ys.tolist())
                        )

    # Update roi_pixel_log with extended masks if forehead extension was applied
    # This ensures the video and PNG visualization show the extended ROI
    if (not extract_from_video_instead_of_gray_files and roi_pixel_data and 
        isinstance(roi_pixel_data, list) and len(roi_pixel_data) > 0):
        # Check if forehead extension was applied (roi_landmarks was passed)
        if (not gray_frames_path_is_npy and getattr(configs, 'used_rois', None) and 
            any(is_forehead_roi(rn) for rn in configs.used_rois)):
            print("[ROI Pipeline] Reconstructing masks from extended forehead coordinates...")
            # Reconstruct extended masks from roi_pixel_data coordinates
            for frame_idx, frame_data in enumerate(roi_pixel_data):
                if frame_idx < len(roi_pixel_log):
                    for roi_name in list(roi_pixel_log[frame_idx].keys()):
                        if is_forehead_roi(roi_name) and roi_name in frame_data:
                            if "coords" in frame_data[roi_name]:
                                coords = frame_data[roi_name]["coords"]
                                if coords:  # Only reconstruct if coords are not empty
                                    height, width = roi_pixel_log[frame_idx][roi_name].shape
                                    new_mask = np.zeros((height, width), dtype=np.uint8)
                                    for x, y in coords:
                                        if 0 <= y < height and 0 <= x < width:
                                            new_mask[y, x] = 255
                                    roi_pixel_log[frame_idx][roi_name] = new_mask
        elif gray_frames_path_is_npy and getattr(configs, 'used_rois', None) and any(is_forehead_roi(rn) for rn in configs.used_rois):
            print("[ROI Pipeline] Reconstructing masks from extended forehead coordinates (NPY)...")
            # Same logic for NPY frames
            for frame_idx, frame_data in enumerate(roi_pixel_data):
                if frame_idx < len(roi_pixel_log):
                    for roi_name in list(roi_pixel_log[frame_idx].keys()):
                        if is_forehead_roi(roi_name) and roi_name in frame_data:
                            if "coords" in frame_data[roi_name]:
                                coords = frame_data[roi_name]["coords"]
                                if coords:
                                    height, width = roi_pixel_log[frame_idx][roi_name].shape
                                    new_mask = np.zeros((height, width), dtype=np.uint8)
                                    for x, y in coords:
                                        if 0 <= y < height and 0 <= x < width:
                                            new_mask[y, x] = 255
                                    roi_pixel_log[frame_idx][roi_name] = new_mask

    roi_pixel_data_for_return = roi_pixel_data

    if configs.timespan_signal_to_look_at is not None:
        # Save ROI masked video for the selected timespan for verification
        start_time, end_time = configs.timespan_signal_to_look_at
        start_frame = int(start_time * configs.fps)
        end_frame = int(end_time * configs.fps)
        os.makedirs(os.path.dirname(configs.path_video_tracked_face), exist_ok=True)
        if gray_frames_path_is_npy:
            write_roi_tracked_video_from_npy_frames(
                frame_stack=npy_frames_slice,
                roi_mask_log=roi_pixel_log,
                output_path=configs.path_video_tracked_face,
                fps=configs.fps,
                start_frame=0,
                end_frame=None,
            )
        else:
            write_roi_tracked_video_from_gray_frames(
                gray_dir=configs.path_gray_frames,
                roi_mask_log=roi_pixel_log,
                output_path=configs.path_video_tracked_face,
                fps=configs.fps,
                start_frame=start_frame,
                end_frame=end_frame,
            )
        roi_pixel_data_for_return = roi_pixel_data


        # Save a snapshot of the fifth frame (offset 4) AFTER the timespan start.
        # `roi_pixel_log` (and npy_frames_slice) are sliced to the timespan, so the
        # mask is indexed by the local offset; the underlying full gray/asc/video
        # frame must be read at the GLOBAL index start_frame + offset so the overlaid
        # mask matches the displayed frame.
        desired_offset = 4  # 0-based index -> 4 is the fifth frame after the start
        # Local index into the (timespan-sliced) roi_pixel_log / npy_frames_slice.
        roi_log_index = desired_offset
        if roi_log_index < 0:
            roi_log_index = 0
        if roi_log_index >= len(roi_pixel_log):
            roi_log_index = len(roi_pixel_log) - 1
        # Global frame index into the full gray/asc files and the original video.
        source_frame_index = (start_frame or 0) + roi_log_index

        roi_masks = roi_pixel_log[roi_log_index]
        output_dir = os.path.dirname(configs.path_video_tracked_face) or configs.path_gray_frames
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"roi_frame_{source_frame_index:06d}.png")

        # If extracting from video, read the selected frame of the video for visualization, else read the corresponding gray frame
        if extract_from_video_instead_of_gray_files:
            cap = cv2.VideoCapture(configs.path_video)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_POS_FRAMES, source_frame_index)
                ret, frame = cap.read()
                if ret and frame is not None:
                    if frame.dtype != np.uint8:
                        vmin, vmax = np.percentile(frame, [1, 99])
                        frame_clipped = np.clip(frame, vmin, vmax)
                        display_frame = cv2.normalize(frame_clipped, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    else:
                        display_frame = frame.copy()
                cap.release()
        else:
            if gray_frames_path_is_npy:
                # npy_frames_slice is sliced to the timespan, so use the local offset
                # (roi_log_index), which matches roi_pixel_log indexing.
                idx_in_slice = max(0, min(roi_log_index, len(npy_frames_slice) - 1))
                frame = npy_frames_slice[idx_in_slice]
                vmin, vmax = np.percentile(frame, [1, 99])
                frame_clipped = np.clip(frame, vmin, vmax)
                display_frame = cv2.normalize(frame_clipped, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            else:
                files_in_dir = [
                    f for f in os.listdir(configs.path_gray_frames)
                    if os.path.isfile(os.path.join(configs.path_gray_frames, f))
                ]
                if not files_in_dir:
                    raise ValueError(f"No files found in {configs.path_gray_frames}")

                sample_ext = os.path.splitext(files_in_dir[0])[1].lower()
                if sample_ext == ".asc":
                    asc_paths = sorted(
                        [os.path.join(configs.path_gray_frames, f) for f in files_in_dir if f.lower().endswith(".asc")]
                    )
                    if source_frame_index >= len(asc_paths):
                        # clamp
                        frame_idx = len(asc_paths) - 1
                    else:
                        frame_idx = source_frame_index

                    frame = _parse_asc_file(asc_paths[frame_idx])
                    if configs.asc_unit == "kelvin":
                        frame = _asc_to_kelvin_x100(frame)

                    vmin, vmax = np.percentile(frame, [1, 99])
                    frame_clipped = np.clip(frame, vmin, vmax)
                    display_frame = cv2.normalize(frame_clipped, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                else:
                    # Read the corresponding gray frame for visualization
                    _, gray_files = sort_grayfiles_with_interpolations(configs.path_gray_frames)
                    if source_frame_index >= len(gray_files):
                        frame_idx = len(gray_files) - 1
                    else:
                        frame_idx = source_frame_index

                    frame = load_gray_frame(os.path.join(configs.path_gray_frames, gray_files[frame_idx]))
                    vmin, vmax = np.percentile(frame, [1, 99])
                    frame_clipped = np.clip(frame, vmin, vmax)
                    display_frame = cv2.normalize(frame_clipped, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

            overlay = (
                cv2.cvtColor(display_frame, cv2.COLOR_GRAY2BGR)
                if display_frame.ndim == 2
                else display_frame.copy()
            )
            colors = [
                (0, 255, 0),
                (0, 0, 255),
                (255, 0, 0),
                (255, 255, 0),
                (255, 0, 255),
                (0, 255, 255),
            ]
            for idx, (roi_name, mask) in enumerate(roi_masks.items()):
                if mask.shape != overlay.shape[:2]:
                    print(
                        f"Warning: ROI mask shape {mask.shape} does not match frame shape {overlay.shape[:2]} for {roi_name}"
                    )
                    continue
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                color = colors[idx % len(colors)]
                cv2.drawContours(overlay, contours, -1, color, 1)

            cv2.imwrite(output_path, overlay)
            print(
                f"Saved ROI snapshot (frame {source_frame_index}, offset {desired_offset} "
                f"after timespan start) to: {output_path}"
            )

    # Plot
    if configs.plot_steps and extract_from_video_instead_of_gray_files:
        plot_roi_mean_signals(roi_pixel_data=roi_pixel_data_for_return) 
    elif configs.plot_steps and not extract_from_video_instead_of_gray_files:
        plot_roi_temperature_means(roi_pixel_data=roi_pixel_data_for_return, fps=configs.fps)

    return roi_pixel_data_for_return, roi_pixel_log