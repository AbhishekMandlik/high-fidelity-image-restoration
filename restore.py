"""Restore missing image pixels with regularized low-rank matrix completion."""

import numpy as np


def restore(image, observed, *, rank=8, steps=40, regularization=0.05,
            method="als", seed=42):
    """Fit a masked matrix factorization to an image in the range [0, 1].

    Only observed pixels enter the objective. Returned observed pixels
    retain their original values.
    """
    image = np.asarray(image, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    if image.ndim != 2 or image.shape != observed.shape or not observed.any():
        raise ValueError("Provide a grayscale image and a matching, nonempty mask")
    if not isinstance(rank, int) or not 1 <= rank <= min(image.shape):
        raise ValueError("rank must be between 1 and the smallest image dimension")
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("regularization must be positive and finite")
    if method not in {"als", "gradient"}:
        raise ValueError("method must be 'als' or 'gradient'")
    pixels = image[observed]
    if not np.all(np.isfinite(pixels) & (pixels >= 0) & (pixels <= 1)):
        raise ValueError("Observed pixels must be finite and in [0, 1]")

    mean = pixels.mean()
    target = np.where(observed, image - mean, 0.0)
    rng = np.random.default_rng(seed)
    rows, columns = image.shape
    u = rng.normal(0, 0.1, (rows, rank))
    v = rng.normal(0, 0.1, (columns, rank))
    penalty = regularization * np.eye(rank)

    for _ in range(steps):
        if method == "als":
            u = _solve_rows(target, observed, v, penalty)
            v = _solve_rows(target.T, observed.T, u, penalty)
        else:
            residual = np.where(observed, u @ v.T - target, 0.0)
            rate_u = 1 / (np.linalg.norm(v, ord=2) ** 2 + regularization)
            u -= rate_u * (residual @ v + regularization * u)
            residual = np.where(observed, u @ v.T - target, 0.0)
            rate_v = 1 / (np.linalg.norm(u, ord=2) ** 2 + regularization)
            v -= rate_v * (residual.T @ u + regularization * v)

    estimate = np.clip(u @ v.T + mean, 0.0, 1.0)
    return np.where(observed, image, estimate)


def _solve_rows(target, mask, factors, penalty):
    fitted = np.empty((len(target), factors.shape[1]))
    for index, (row, observed) in enumerate(zip(target, mask)):
        basis = factors[observed]
        fitted[index] = np.linalg.solve(basis.T @ basis + penalty,
                                        basis.T @ row[observed])
    return fitted
