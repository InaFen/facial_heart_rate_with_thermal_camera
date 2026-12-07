"""Functionality:

Calculates signal-quality scores, generates a PPG-like signal from ROI signals, and
extracts a smooth heart-rate curve from its time-frequency representation.

Usage:
    These helpers are used by the Nair reimplementation. Their signal and frequency
    settings are supplied by the pipeline configuration.
"""

import numpy as np

def compute_quality_index(signal, fs, normal_hr_freq):
    """
    Compute the quality index Q(z) for a given PPG signal.

    Parameters:
    - signal: Input PPG signal segment.
    - fs: Sampling frequency.
    - normal_hr_freq: Normal heart rate frequency (scalar) in Hz.

    Returns:
    - Q: Quality index for the signal.
    """
    # Compute the Fourier Transform
    n = len(signal)
    fft_signal = np.fft.fft(signal)
    freqs = np.fft.fftfreq(n, 1/fs)

    # Compute the magnitude of the Fourier Transform
    magnitude = np.abs(fft_signal)

    # Only consider positive frequencies
    pos_mask = freqs >= 0
    freqs_pos = freqs[pos_mask]
    magnitude_pos = magnitude[pos_mask]

    # Find the indices corresponding to the normal heart rate range
    # Numerator: 3/4 to 5/4 of normal_hr_freq
    # Denominator: 1/2 to 2 times normal_hr_freq
    idx_numerator = np.where((freqs_pos >= (0.75 * normal_hr_freq)) & (freqs_pos <= (1.25 * normal_hr_freq)))
    idx_denominator = np.where((freqs_pos >= (0.5 * normal_hr_freq)) & (freqs_pos <= (2 * normal_hr_freq)))

    # Compute the numerator: integral over the heart rate band
    numerator = np.trapz(magnitude_pos[idx_numerator], freqs_pos[idx_numerator])

    # Compute the denominator: integral over the entire positive frequency range
    denominator = np.trapz(magnitude_pos[idx_denominator], freqs_pos[idx_denominator])

    # Compute the quality index
    quality_index = numerator / denominator

    return quality_index


def generate_ppg_signal(signals, fs, normal_hr_freq):
    """
    Generate PPG signal by selecting and summing high-quality components.

    Parameters:
    - signals: list or array of candidate signals (e.g., from SVD components)
    - fs: sampling frequency
    - normal_hr_freq: normal heart rate frequency in Hz

    Returns:
    - ppg_signal: combined PPG signal
    """
    # Step 1: Compute quality index for each signal
    quality_indexs = [compute_quality_index(s, fs, normal_hr_freq) for s in signals]

    for i, q in enumerate(quality_indexs):
        print(f"Component {i}: Quality Index = {q}")

    # Step 2: Rank signals by quality (descending)
    sorted_indices = np.argsort(quality_indexs)[::-1]

    # Step 3: Sum signals until quality decreases
    cumulative_signal = np.zeros_like(signals[0])
    quality_previous = 0
    signal_previous = np.zeros_like(signals[0])

    for idx in sorted_indices:
        cumulative_signal += signals[idx]
        cumulative_quality = compute_quality_index(cumulative_signal, fs, normal_hr_freq)
        if cumulative_quality < quality_previous:
            break  # Stop if adding this component decreases quality
        signal_previous = cumulative_signal.copy()
        quality_previous = cumulative_quality
        print(f"Added component {idx}, Cumulative Quality Index = {cumulative_quality}")
        

    return signal_previous


def extract_curve(stft_magnitude, heart_rate_candidates,smoothness_penalty):
    """  
    Extract the heart rate curve from the STFT magnitude.
    Maximum-likelihood path estimation with temporal smoothness constraint in time-frequency space
    
    Parameters:
    - stft_magnitude: 2D array of shape (time_windows, hr_candidates (amplitudes of frequencies at time window)) representing the magnitude of the STFT for each heart rate candidate at each time window.
    - heart_rate_candidates: 1D array of heart rate candidate values corresponding to the columns of stft_magnitude.
    - smoothness_penalty: scalar value that controls the penalty for large changes in heart rate between consecutive time windows (default: 0.1).
    
    Returns:
    - estimated_heart_rate: 1D array of the estimated heart rate curve over time,"""
    n_time_windows, n_hr_candidates = stft_magnitude.shape

    # From formula: log|S_PPG|
    log_spectral_energy = np.log(
        stft_magnitude + 1e-12
    )  # Add small constant to avoid log(0)

    # Initialize
    best_path_score = np.zeros(
        (n_time_windows, n_hr_candidates)
    )
    best_previous_candidate = np.zeros(
        (n_time_windows, n_hr_candidates),
        dtype=int
    )

    best_path_score[0] = log_spectral_energy[0]

    for time_index in range(1, n_time_windows):
        for current_hr_index in range(n_hr_candidates):
            current_hr_value = heart_rate_candidates[
                current_hr_index
            ]

            # from formula: λ∣cc(t)−cc(t−1)∣
            transition_scores = (
                best_path_score[time_index - 1]
                - smoothness_penalty
                * np.abs(
                    current_hr_value
                    - heart_rate_candidates
                )
            )

            best_previous_index = np.argmax(
                transition_scores
            )

            # From formula: Indirectly compute sum of log|S_PPG|
            best_path_score[
                time_index,
                current_hr_index
            ] = (
                log_spectral_energy[
                    time_index,
                    current_hr_index
                ]
                + transition_scores[
                    best_previous_index
                ]
            )

            best_previous_candidate[
                time_index,
                current_hr_index
            ] = best_previous_index

    # Find best ending HR candidate
    best_final_hr_index = np.argmax(
        best_path_score[-1]
    )

    # Store optimal HR indices over time
    optimal_hr_indices = np.zeros(
        n_time_windows,
        dtype=int
    )

    # Set final HR candidate
    optimal_hr_indices[-1] = best_final_hr_index

    # Move backward through time
    #
    # Follow stored pointers to reconstruct
    # globally optimal HR trajectory
    for time_index in range(
        n_time_windows - 1,
        0,
        -1
    ):

        optimal_hr_indices[
            time_index - 1
        ] = best_previous_candidate[
            time_index,
            optimal_hr_indices[time_index]
        ]

    # Convert candidate indices -> BPM values
    estimated_heart_rate = (
        heart_rate_candidates[
            optimal_hr_indices
        ]
    )

    return estimated_heart_rate