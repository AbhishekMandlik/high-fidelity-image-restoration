"""Compare image completion methods on a reproducible missing-pixel mask."""

import argparse
from pathlib import Path

import numpy as np

from restore import restore


def synthetic_image():
    axis = np.linspace(-1, 1, 96)
    x, y = np.meshgrid(axis, axis)
    return np.clip(0.46 + 0.2 * np.cos(10 * x) * np.sin(7 * y)
                   + 0.30 * np.exp(-12 * ((x - 0.3) ** 2 + (y + 0.2) ** 2))
                   - 0.18 * np.exp(-20 * ((x + 0.4) ** 2 + (y - 0.4) ** 2)),
                   0, 1)


def psnr(reference, estimate, missing):
    mse = np.mean((reference[missing] - estimate[missing]) ** 2)
    return np.inf if mse == 0 else -10 * np.log10(mse)


def write_pgm(path, image):
    pixels = np.rint(255 * image).astype(np.uint8)
    height, width = pixels.shape
    path.write_bytes(f"P5\n{width} {height}\n255\n".encode("ascii") + pixels.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--missing", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.missing < 1:
        parser.error("--missing must be between 0 and 1")

    image = synthetic_image()
    rng = np.random.default_rng(42)
    mask = rng.random(image.shape) >= args.missing
    if not mask.any() or mask.all():
        parser.error("mask needs both observed and missing pixels")
    corrupted = np.where(mask, image, 0)
    baseline = np.where(mask, image, image[mask].mean())
    als = restore(corrupted, mask, method="als")
    gradient = restore(corrupted, mask, method="gradient")

    args.output.mkdir(parents=True, exist_ok=True)
    for name, pixels in (("original", image), ("masked", corrupted),
                         ("mean-fill", baseline), ("als", als), ("gradient", gradient)):
        write_pgm(args.output / f"{name}.pgm", pixels)
    for name, pixels in (("Mean fill", baseline), ("ALS", als), ("Gradient", gradient)):
        print(f"{name}: {psnr(image, pixels, ~mask):.2f} dB on missing pixels")


if __name__ == "__main__":
    main()
