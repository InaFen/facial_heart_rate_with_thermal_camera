"""Functionality:

Extracts temperature values from a ``.asc`` file and displays them as an image.

Usage:
    Set the input file and extraction/display settings in ``main()``, then run this
    script with Python. Replace the stand-in input path with your own file path.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def extract_thermal_data(
    filepath: Path,
    width: int,
    height: int,
    data_start_line: int,
    separator: str,
    encoding: str,
):
    """
    Extract thermal data from ASCII file.
    
    Reads the configured data rows and converts decimal commas to decimal points.
    
    Args:
        filepath: Path to the ASCII file
        width: Expected number of values in each row.
        height: Expected number of data rows.
        data_start_line: Zero-based line index where data begins.
        separator: Column separator in the data rows.
        encoding: Text encoding used by the source file.
        
    Returns:
        np.ndarray: A ``(height, width)`` array of float values.
    """
    thermal_data = []
    
    with open(filepath, "r", encoding=encoding) as file:
        lines = file.readlines()
    
    for i in range(data_start_line, len(lines)):
        line = lines[i].strip()
        
        # Skip empty lines
        if not line:
            continue
        
        # Replace commas with dots to convert European decimal format to standard
        line = line.replace(',', '.')
        
        values = line.split(separator)
        
        # Convert to float and filter out empty strings
        row_data = [float(val) for val in values if val.strip()]
        
        if len(row_data) == width:
            thermal_data.append(row_data)
    
    # Convert to numpy array and validate the expected image dimensions.
    thermal_array = np.array(thermal_data, dtype=np.float32)
    if thermal_array.shape != (height, width):
        raise ValueError(
            f"Expected shape ({height}, {width}), but got {thermal_array.shape}. "
            f"Check the configured data start line and frame dimensions."
        )
    
    return thermal_array


def display_thermal_image(
    thermal_data,
    title: str,
    cmap: str,
    show_colorbar: bool,
    figure_size: tuple[float, float],
):
    """
    Display thermal data as an image.
    
    Args:
        thermal_data (np.ndarray): 2D array of temperature values.
        title (str): Title for the image.
        cmap (str): Colormap name (for example, 'hot' or 'viridis').
                   Other options: 'viridis', 'plasma', 'inferno', 'magma', 'twilight', etc.
        show_colorbar (bool): Whether to display a colorbar.
        figure_size: Figure size in inches.
        
    Returns:
        None (displays the image in a matplotlib window)
    """
    plt.figure(figsize=figure_size)
    
    # Display the thermal data as an image
    im = plt.imshow(thermal_data, cmap=cmap, aspect='auto', origin='upper')
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('X Pixel', fontsize=12)
    plt.ylabel('Y Pixel', fontsize=12)
    
    if show_colorbar:
        cbar = plt.colorbar(im, label='Temperature (°C)', pad=0.02)
    
    plt.tight_layout()
    plt.show()


def main() -> None:
    filepath = Path("path/to/thermal/recording.asc")
    frame_width = 640
    frame_height = 512
    data_start_line = 16
    data_separator = ";"
    file_encoding = "iso-8859-1"
    image_title = "Thermal Image from Thermal Data"
    colormap = "hot"
    show_colorbar = True
    figure_size = (12, 8)

    thermal_data = extract_thermal_data(
        filepath=filepath,
        width=frame_width,
        height=frame_height,
        data_start_line=data_start_line,
        separator=data_separator,
        encoding=file_encoding,
    )
    print(thermal_data.shape)
    display_thermal_image(
        thermal_data,
        title=image_title,
        cmap=colormap,
        show_colorbar=show_colorbar,
        figure_size=figure_size,
    )


if __name__ == "__main__":
    main()