import os
import sys
from typing import Tuple
import numpy as np
import tifffile as tiff
from PIL import Image
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

#!/usr/bin/env python3
# ReadTIFF.py
# Read "NONAME000.TIF" as a 2D histogram (i.e., a 2D array where pixel values are counts/intensities)

rangeX=[1350,2550]
rangeY=[600,2000]

def _to_grayscale(arr: np.ndarray) -> np.ndarray:
    """
    Convert an image array to 2D grayscale.
    Supports:
      - (H, W)               -> returned as-is
      - (H, W, 1)            -> squeeze to (H, W)
      - (H, W, 3) or (H, W, 4) -> convert using ITU-R BT.601 luma
      - (N, H, W) (multi-page) -> take first page
    """
    # Multi-page: take first page
    if arr.ndim == 3 and arr.shape[0] > 1 and (arr.shape[1] > 8 and arr.shape[2] > 8):
        # Heuristic: (N, H, W) rather than (H, W, C)
        arr = arr[0]

    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        gray = arr[..., 0]
    elif arr.ndim == 3 and arr.shape[-1] in (3, 4):
        rgb = arr[..., :3].astype(np.float64)
        # ITU-R BT.601 luma coefficients
        weights = np.array([0.2989, 0.5870, 0.1140], dtype=np.float64)
        gray = np.tensordot(rgb, weights, axes=([-1], [0]))
    else:
        raise ValueError(f"Unsupported TIFF shape for grayscale conversion: {arr.shape}")

    return gray

def read_tiff_as_hist2d(path: str) -> np.ndarray:
    """
    Load a TIFF image and return a 2D numpy array representing the histogram image.
    Pixel intensities are preserved (no normalization). Output dtype is float64.
    """
    img = None
    # Try tifffile (best for TIFF), then PIL
    try:
        img = tiff.imread(path)
    except Exception:
        try:
            with Image.open(path) as im:
                # If multi-frame, take first frame
                try:
                    im.seek(0)
                except EOFError:
                    pass
                img = np.array(im)
        except Exception as e:
            raise RuntimeError(f"Failed to read TIFF at {path}: {e}") from e

    gray = _to_grayscale(np.asarray(img))
    # Convert to float for downstream numeric processing
    hist2d = gray.astype(np.float64, copy=False)
    return hist2d

def main(argv: list[str]) -> int:
    # Default to "NONAME000.TIF" relative to this script's directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_path = os.path.join(script_dir, "NONAME000.TIF")
    path = argv[1] if len(argv) > 1 else default_path

    hist2d = read_tiff_as_hist2d(path)
    print(f"Loaded 2D histogram from: {path}")
    print(f"Shape: {hist2d.shape}, dtype: {hist2d.dtype}")
    # Optional: quick visualization if matplotlib is available
    plt.imshow(hist2d, cmap="inferno", origin="lower", aspect="auto")
    plt.colorbar(label="Intensity / Counts")
    plt.title(os.path.basename(path))
    plt.tight_layout()
    out_path = os.path.splitext(path)[0] + "_hist2d.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved 2D histogram PNG to: {out_path}")


    # Clamp ranges to image bounds (inclusive indices)
    H, W = hist2d.shape
    x0, x1 = sorted(int(v) for v in rangeX)
    y0, y1 = sorted(int(v) for v in rangeY)
    x0 = max(0, min(W - 1, x0))
    x1 = max(0, min(W - 1, x1))
    y0 = max(0, min(H - 1, y0))
    y1 = max(0, min(H - 1, y1))

    # Extract subregion and compute projections
    sub = hist2d[y0:y1 + 1, x0:x1 + 1]
    proj_x = sub.sum(axis=0)  # projection along X within [x0:x1], summing over Y in [y0:y1]
    proj_y = sub.sum(axis=1)  # projection along Y within [y0:y1], summing over X in [x0:x1]

    # Save projections
    base = os.path.splitext(path)[0]

    # Save X projection as a standalone PNG line plot
    fig_x, ax_x = plt.subplots(figsize=(6, 3))
    ax_x.plot(np.arange(x0, x1 + 1), proj_x, lw=1)
    ax_x.set_title(f"X projection (Y in [{y0}, {y1}])")
    ax_x.set_xlabel("X index")
    ax_x.set_ylabel("Sum over Y")
    fig_x.tight_layout()
    plt.close(fig_x)

    # Save Y projection as a standalone PNG line plot
    fig_y, ax_y = plt.subplots(figsize=(6, 3))
    ax_y.plot(np.arange(y0, y1 + 1), proj_y, lw=1)
    ax_y.set_title(f"Y projection (X in [{x0}, {x1}])")
    ax_y.set_xlabel("Y index")
    ax_y.set_ylabel("Sum over X")
    fig_y.tight_layout()
    plt.close(fig_y)

    print(f"Saved X-projection PNG and Y-projection PNG.")

    # Plot projections
    fig, axs = plt.subplots(2, 1, figsize=(8, 6), constrained_layout=True)
    axs[0].plot(np.arange(x0, x1 + 1), proj_x, lw=1)
    axs[0].set_title(f"X projection (Y in [{y0}, {y1}])")
    axs[0].set_xlabel("X index")
    axs[0].set_ylabel("Sum over Y")

    axs[1].plot(np.arange(y0, y1 + 1), proj_y, lw=1)
    axs[1].set_title(f"Y projection (X in [{x0}, {x1}])")
    axs[1].set_xlabel("Y index")
    axs[1].set_ylabel("Sum over X")

    # Find dips (local minima) by inverting the curves and using find_peaks
    # You can tune find_peaks with parameters like: height, threshold, distance, prominence, width, etc.
    # Example: require dips to be at least 'prominence=50' and separated by 'distance=10' pixels
    dips_x, _ = find_peaks(-proj_x, prominence=50, distance=50)
    dips_y, _ = find_peaks(-proj_y, prominence=50, distance=50)

    # Optionally, mark dips on the plots
    axs[0].plot(x0 + dips_x, proj_x[dips_x], "rv", label="Dips")
    axs[1].plot(y0 + dips_y, proj_y[dips_y], "rv", label="Dips")
    for ax in axs:
        ax.legend()

    # Save the combined plot with dips marked
    proj_plot_path = f"{base}_projections_with_dips_x{x0}-{x1}_y{y0}-{y1}.png"
    fig.savefig(proj_plot_path, dpi=150, bbox_inches="tight")
    print(f"Saved projections plot with dips to: {proj_plot_path}")
    
    # Compute distances between consecutive dips separately for X and Y
    dip_distances_x = np.diff(dips_x)
    dip_distances_y = np.diff(dips_y)

    # Merge the two populations
    dip_distances = np.concatenate([dip_distances_x, dip_distances_y])
    dip_distances.sort()

    # Plot histogram of dip distances
    plt.figure(figsize=(6, 4))
    plt.hist(dip_distances, bins="auto", color="skyblue", edgecolor="black")
    plt.xlabel("Distance between dips (pixels)")
    plt.ylabel("Count")
    plt.title("Histogram of dip-to-dip distances (X and Y combined)")
    hist_path = f"{base}_dip_distance_histogram.png"
    plt.tight_layout()
    plt.savefig(hist_path, dpi=150)
    plt.close()
    print(f"Saved dip distance histogram to: {hist_path}")

    # Calculate mean and error on the mean
    if dip_distances.size > 0:
        mean_dist = np.mean(dip_distances)
        error_mean = np.std(dip_distances, ddof=1) / np.sqrt(dip_distances.size)
        #print(f"Mean pixel size distance: {mean_dist:.2f} ± {error_mean:.2f} pixels")
        pixel_size_mm = 4000.0 / mean_dist
        error_pixel_size_mm = 4000.0 * error_mean / (mean_dist ** 2)
        print(f"Pixel size: {pixel_size_mm:.2f} ± {error_pixel_size_mm:.2f} um")
    else:
        print("No dip distances found.")

    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))