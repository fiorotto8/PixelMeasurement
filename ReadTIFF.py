import os
import sys
import argparse
import numpy as np
import tifffile as tiff
from PIL import Image
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

#!/usr/bin/env python3
# ReadTIFF.py
# Read a TIFF file as a 2D histogram (i.e., a 2D array where pixel values are counts/intensities)

rangeX=[1650,2800]
rangeY=[300,1000]


def parse_index_range(value: str) -> list[int]:
    parts = value.replace(",", ":").split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("range must be START:END or START,END")
    try:
        return [int(parts[0]), int(parts[1])]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("range values must be integers") from exc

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

def parse_args(argv: list[str]) -> argparse.Namespace:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_path = os.path.join(script_dir, "NONAME000.TIF")

    parser = argparse.ArgumentParser(
        description="Read a TIFF image, find dip distances, and calculate pixel size."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=default_path,
        help=f"Input TIFF file path (default: {default_path})",
    )
    parser.add_argument(
        "dip_distance_um",
        nargs="?",
        type=float,
        default=5000.0,
        help="Real distance between dips in micrometers (default: 5000.0)",
    )
    parser.add_argument(
        "-d",
        "--dip-distance-um",
        dest="dip_distance_um_option",
        type=float,
        help="Real distance between dips in micrometers. Overrides the positional value.",
    )
    parser.add_argument(
        "--x-range",
        type=parse_index_range,
        default=rangeX,
        metavar="START:END",
        help=f"X index cut range, inclusive (default: {rangeX[0]}:{rangeX[1]})",
    )
    parser.add_argument(
        "--y-range",
        type=parse_index_range,
        default=rangeY,
        metavar="START:END",
        help=f"Y index cut range, inclusive (default: {rangeY[0]}:{rangeY[1]})",
    )
    parser.add_argument(
        "--dip-prominence",
        type=float,
        default=50,
        help="Minimum dip prominence for find_peaks on inverted projections (default: 50)",
    )
    parser.add_argument(
        "--dip-distance",
        type=float,
        default=75,
        help="Minimum distance between dips in pixels for find_peaks (default: 75)",
    )
    args = parser.parse_args(argv[1:])
    if args.dip_distance_um_option is not None:
        args.dip_distance_um = args.dip_distance_um_option
    return args

def main(argv: list[str]) -> int:
    args = parse_args(argv)
    path = args.path
    dip_distance_um = args.dip_distance_um
    x_range = args.x_range
    y_range = args.y_range
    dip_prominence = args.dip_prominence
    dip_distance = args.dip_distance

    hist2d = read_tiff_as_hist2d(path)
    print(f"Loaded 2D histogram from: {path}")
    print(f"Shape: {hist2d.shape}, dtype: {hist2d.dtype}")
    print(f"Real dip-to-dip distance: {dip_distance_um:.2f} um")
    print(f"Requested index cuts: X={x_range[0]}:{x_range[1]}, Y={y_range[0]}:{y_range[1]}")
    print(f"Dip finding parameters: prominence={dip_prominence}, distance={dip_distance}")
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
    x0, x1 = sorted(int(v) for v in x_range)
    y0, y1 = sorted(int(v) for v in y_range)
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
    dips_x, _ = find_peaks(-proj_x, prominence=dip_prominence, distance=dip_distance)
    dips_y, _ = find_peaks(-proj_y, prominence=dip_prominence, distance=dip_distance)

    # Optionally, mark dips on the plots
    axs[0].plot(x0 + dips_x, proj_x[dips_x], "rv", label="Dips")
    axs[1].plot(y0 + dips_y, proj_y[dips_y], "rv", label="Dips")
    for ax in axs:
        ax.legend()

    # Save the combined plot with dips marked
    proj_plot_path = f"{base}_projections_with.png"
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
        pixel_size_um = dip_distance_um / mean_dist
        error_pixel_size_um = dip_distance_um * error_mean / (mean_dist ** 2)
        print(f"Pixel size: {pixel_size_um:.2f} ± {error_pixel_size_um:.2f} um")
    else:
        print("No dip distances found.")

    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
