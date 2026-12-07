"""Utilities for evaluating block-shuffled predicted signals."""

import json
from pathlib import Path
from typing import Callable
import zlib

import matplotlib.pyplot as plt
import numpy as np


def time_shuffle_signal(
    signal: np.ndarray,
    sampling_frequency: float,
    block_size_seconds: float = 1.0,
    random_seed: int = 42,
) -> np.ndarray:
    """Randomly permute blocks of consecutive time samples."""
    signal = np.asarray(signal)
    block_size = int(round(block_size_seconds * sampling_frequency))
    if block_size < 1:
        raise ValueError("Block size must be at least one sample.")

    rng = np.random.default_rng(random_seed)
    blocks = [
        signal[i:i + block_size]
        for i in range(0, len(signal), block_size)
    ]
    permutation = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in permutation], axis=0)


def plot_original_vs_shuffled_signal(
    original_signal: np.ndarray,
    shuffled_signal: np.ndarray,
    output_path: str | Path,
    fs: float = 8.76,
) -> None:
    """Plot original and time-shuffled one-dimensional signals against time."""
    original_signal = np.asarray(original_signal).squeeze()
    shuffled_signal = np.asarray(shuffled_signal).squeeze()
    if original_signal.ndim != 1 or shuffled_signal.ndim != 1:
        raise ValueError("Expected one-dimensional signals.")
    if len(original_signal) != len(shuffled_signal):
        raise ValueError("Original and shuffled signals must have equal length.")

    time = np.arange(len(original_signal)) / fs
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    axes[0].plot(time, original_signal, linewidth=0.8)
    axes[0].set_title("Original predicted signal")
    axes[0].set_ylabel("Signal amplitude")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(time, shuffled_signal, linewidth=0.8)
    axes[1].set_title("Time-shuffled predicted signal")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Signal amplitude")
    axes[1].grid(True, alpha=0.3)
    fig.suptitle("Original vs. time-shuffled signal")
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate_time_shuffled_signal(
    results: str | Path,
    output_csv: str | Path,
    random_seed: int = 42,
    evaluation_function: Callable[..., dict[str, object]] | None = None,
    **evaluation_kwargs,
) -> dict:
    """Evaluate a block-shuffled prediction using the regular metric pipeline."""
    data = np.load(results, allow_pickle=True)
    try:
        shuffled_data = {key: data[key].copy() for key in data.files}
    finally:
        data.close()

    predicted_signal = shuffled_data["predicted_signal"]
    metadata = shuffled_data.get("metadata")
    if isinstance(metadata, np.ndarray) and metadata.ndim == 0:
        metadata = metadata.item()
    if isinstance(metadata, bytes):
        metadata = metadata.decode("utf-8")
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    if not isinstance(metadata, dict) or metadata.get("fps") is None:
        raise ValueError(
            "Original NPZ metadata must include 'fps' (predicted sampling frequency)."
        )
    sampling_frequency = float(metadata["fps"])

    shuffled_data["predicted_signal"] = time_shuffle_signal(
        predicted_signal,
        sampling_frequency=sampling_frequency,
        block_size_seconds=4.0,
        random_seed=random_seed,
    )

    shuffled_folder = Path("saved_results/new_approach/random_experiment")
    shuffled_folder.mkdir(parents=True, exist_ok=True)
    shuffled_npz_path = shuffled_folder / (
        Path(results).stem + "_time_shuffled.npz"
    )
    np.savez_compressed(shuffled_npz_path, **shuffled_data)

    if evaluation_function is None:
        try:
            from src.metrics.metric_pipeline import evaluate_prediction_against_ground_truth
        except ModuleNotFoundError:  # Running this module from src/metrics directly.
            from metric_pipeline import evaluate_prediction_against_ground_truth
        evaluation_function = evaluate_prediction_against_ground_truth

    output_data = evaluation_function(
        results=shuffled_npz_path,
        output_root=shuffled_folder / "metric_results",
        csv_output_path=output_csv,
        add_random_signals=False,
        **evaluation_kwargs,
    )

    plot_path = (
        shuffled_folder
        / "metric_results"
        / shuffled_npz_path.stem
        / "original_vs_shuffled.png"
    )
    plot_original_vs_shuffled_signal(
        original_signal=predicted_signal,
        shuffled_signal=shuffled_data["predicted_signal"],
        output_path=plot_path,
        fs=output_data["predicted_fs"],
    )
    return output_data


def batch_evaluate_time_shuffled(
    input_folder: str | Path,
    output_csv: str | Path,
    random_seed: int = 42,
    individuals=None,
    **evaluation_kwargs,
) -> list[dict]:
    """Evaluate shuffled signals for all NPZ files in a folder."""
    input_folder = Path(input_folder)
    npz_files = sorted(input_folder.rglob("*.npz"))
    if individuals is not None:
        individuals = set(individuals)
        npz_files = [
            path
            for path in npz_files
            if any(individual in str(path) for individual in individuals)
        ]

    print(f"Found {len(npz_files)} NPZ files.")
    all_results = []
    for index, npz_file in enumerate(npz_files, start=1):
        print(
            f"[{index}/{len(npz_files)}] "
            f"Evaluating time-shuffled signal: {npz_file.name}"
        )
        file_seed = (
            random_seed + zlib.crc32(str(npz_file).encode("utf-8"))
        ) % (2**32)
        try:
            output_data = evaluate_time_shuffled_signal(
                results=npz_file,
                output_csv=output_csv,
                random_seed=file_seed,
                **evaluation_kwargs,
            )
            all_results.append(output_data)
        except Exception as exc:
            print(f"Error processing {npz_file}: {exc}")

    print(
        f"Finished time-shuffled evaluation. Successfully evaluated "
        f"{len(all_results)} out of {len(npz_files)} recordings."
    )
    return all_results
