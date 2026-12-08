"""Compare OpenCV preprocessing stages on saved UAVSig spectrograms."""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


RESULTS = Path(__file__).resolve().parents[2] / "Results"
EXAMPLES = RESULTS / "Neural Benchmark/input_examples"
DEFAULT_IMAGE = EXAMPLES / "drone_2000_02_segment_001_db.png"
# Segment 001 of two captures drawn from the four cached development examples.
DEFAULT_SAMPLES = (
    ("drone_2000_02", DEFAULT_IMAGE),
    ("drone_0010_00", EXAMPLES / "drone_0010_00_segment_001_db.png"),
    ("drone_0100_00", EXAMPLES / "drone_0100_00_segment_001_db.png"),
)


def load_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    # Convert the saved 16-bit spectrogram's fixed intensity range to 8-bit.
    if image.dtype == np.uint16:
        image = cv2.convertScaleAbs(image, alpha=1 / 257)
    if image.dtype != np.uint8:
        raise ValueError("Use an 8-bit or 16-bit integer image.")
    if image.ndim == 2:
        return image, image
    original = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA if image.shape[2] == 4
                            else cv2.COLOR_BGR2RGB)
    return original, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def process(gray, manual_threshold=None):
    gaussian = cv2.GaussianBlur(gray, (0, 0), sigmaX=0.4012214, sigmaY=1.0,
                               borderType=cv2.BORDER_REFLECT)
    # OpenCV's clip limit uses its own scale. The tile grid is columns × rows.
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 16)).apply(gray)
    blend_weight = 0.0254577
    blend = cv2.addWeighted(gray, 1 - blend_weight, clahe, blend_weight, 0,
                            dtype=cv2.CV_32F)

    median = cv2.medianBlur(gray, 3)
    if manual_threshold is None:
        cutoff, flags, method = 0, cv2.THRESH_BINARY | cv2.THRESH_OTSU, "Otsu"
    else:
        cutoff, flags, method = manual_threshold, cv2.THRESH_BINARY, "Manual"
    threshold, mask = cv2.threshold(median, cutoff, 255, flags)
    if manual_threshold is None and not np.ptp(median):
        mask.fill(0)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    #closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_REFLECT_101)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    traced = np.zeros_like(gray)
    cv2.drawContours(traced, contours, -1, 255, 1)

    return [
        ("Gaussian", gaussian, ""),
        ("CLAHE", clahe, ""),
        ("CLAHE blend (2.55%)", blend, ""),
        ("Median (3 × 3)", median, ""),
        (f"{method} mask", mask, f"Threshold {threshold:.0f}"),
        #("Morphological closing (3 × 3)", closed, ""),
        ("Contours", traced, ""),
    ]


def draw_panel(axis, image, title):
    axis.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axis.set_title(title)
    axis.set_axis_off()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="*",
                        help="Saved input images (defaults to three UAVSig samples)")
    parser.add_argument("--threshold", type=int, metavar="0–255",
                        help="Set the grayscale cutoff manually (defaults to automatic Otsu)")
    parser.add_argument("--save", type=Path,
                        help="Save a combined PNG comparison instead of opening separate windows")
    args = parser.parse_args()

    if args.threshold is not None and not 0 <= args.threshold <= 255:
        parser.error("--threshold must be an integer from 0 to 255")
    sources = [(path.stem, path) for path in args.images] if args.images else DEFAULT_SAMPLES
    samples = []
    try:
        for name, path in sources:
            original, gray = load_image(path)
            samples.append((name, [("Original image", original, ""), *process(gray, args.threshold)]))
    except ValueError as exc:
        parser.error(str(exc))

    names, sample_panels = zip(*samples)
    stages = list(zip(*sample_panels, strict=True))
    if args.save:
        if len(samples) == 1:
            figure, grid = plt.subplots(2, 4, figsize=(13, 7), layout="constrained")
            figure.suptitle(f"OpenCV preprocessing · {names[0]}")
            for axis, (label, image, detail) in zip(grid.flat, sample_panels[0]):
                draw_panel(axis, image, f"{label} · {detail}" if detail else label)
            for axis in grid.flat[len(stages):]:
                axis.set_visible(False)
        else:
            figure, grid = plt.subplots(len(stages), len(samples), squeeze=False,
                                        figsize=(3.4 * len(samples), 3.3 * len(stages)),
                                        layout="constrained")
            figure.suptitle("OpenCV preprocessing by UAVSig sample")
            for axes, stage in zip(grid, stages, strict=True):
                for axis, name, (label, image, detail) in zip(axes, names, stage, strict=True):
                    title = f"{name}\n{label}"
                    draw_panel(axis, image, f"{title} · {detail}" if detail else title)
        args.save.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.save, format="png", dpi=150)
        print(args.save.resolve())
    else:
        for stage in stages:
            label = stage[0][0]
            figure, grid = plt.subplots(1, len(samples), num=label, squeeze=False,
                                        figsize=(3.8 * len(samples), 4.5), layout="constrained")
            figure.suptitle(label)
            for axis, name, (_, image, detail) in zip(grid[0], names, stage, strict=True):
                draw_panel(axis, image, f"{name}\n{detail}" if detail else name)
        plt.show()


if __name__ == "__main__":
    main()
