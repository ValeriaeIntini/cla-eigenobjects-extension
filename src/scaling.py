"""Computational scaling utilities comparing direct compact SVD and Gram-matrix SVD.

Measures median fit time, traced Python allocation peak (tracemalloc),
analytical float64 working-matrix footprint, rank-k reconstruction error,
and orthogonality defect across growing image resolution d and sample count n.
"""

from __future__ import annotations

import os
import platform
import resource
import sys
import time
import tracemalloc
from typing import Sequence

import numpy as np
import scipy
import sklearn
from scipy.ndimage import zoom

from src.eigenfaces import EigenfacesModel


SOLVER_LABELS = {
    "direct_svd": "Direct compact SVD",
    "gram_svd": "Gram-matrix SVD",
}


def collect_hardware_info() -> dict:
    """Record hardware, software versions, and memory measurement notes."""
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    rss_mib = rss_raw / (1024 ** 2) if sys.platform == "darwin" else rss_raw / 1024.0
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "memory_measurement_note": (
            "traced_peak_mib measures peak Python-allocator memory via tracemalloc "
            "(does not fully capture internal C/LAPACK scratch buffers); "
            "theoretical_working_mib gives analytical float64 matrix storage; "
            "process_max_rss_mib is OS-reported process high-water RSS."
        ),
        "process_max_rss_mib_at_start": round(float(rss_mib), 2),
    }


def theoretical_working_mib(solver: str, d: int, n: int) -> float:
    """Analytical float64 (8 bytes/entry) matrix memory footprint in MiB."""
    r = min(d, n)
    if solver == "direct_svd":
        entries = d * n + d * r + r * n
    elif solver == "gram_svd":
        entries = d * n + r * r + d * r
    else:
        raise ValueError(f"Unknown solver: {solver}")
    return round(float(entries * 8 / (1024 ** 2)), 2)


def resample_faces(X: np.ndarray, old_shape: tuple[int, int], target_size: int) -> np.ndarray:
    """Bilinearly resize grayscale face matrix X (n, h*w) to (n, target_size^2)."""
    h, w = old_shape
    if h == target_size and w == target_size:
        return X.copy()
    imgs = X.reshape(-1, h, w)
    scale_h = target_size / h
    scale_w = target_size / w
    resized = zoom(imgs, (1.0, scale_h, scale_w), order=1)
    resized = np.clip(resized, 0.0, 1.0)
    return resized.reshape(len(X), target_size * target_size).astype(np.float64)


def make_synthetic_face_like_matrix(n: int, d: int, seed: int = 42) -> np.ndarray:
    """
    Generate a reproducible synthetic matrix (n, d) with a realistic face-like
    power-law singular decay (s_i ~ i^-0.75) for offline sample-count scaling tests.
    """
    rng = np.random.default_rng(seed)
    # Build via low-cost structured factors plus mild high-frequency tail
    r_struct = min(200, n, d)
    U = rng.standard_normal((n, r_struct))
    V = rng.standard_normal((r_struct, d))
    decay = 1.0 / (np.arange(1, r_struct + 1) ** 0.75)
    X = (U * decay[np.newaxis, :]) @ V / np.sqrt(d)
    X += 0.05 * rng.standard_normal((n, d))
    X -= X.min()
    max_val = X.max()
    if max_val > 0:
        X /= max_val
    return X.astype(np.float64)


def _time_solver_fit(factory, X: np.ndarray, n_repeats: int = 3):
    """Run n_repeats fits, returning the last fitted model, median ms, and traced peak MiB."""
    times_ms = []
    peak_mib = 0.0
    fitted = None
    for rep in range(n_repeats):
        model = factory()
        if rep == 0:
            tracemalloc.start()
            t0 = time.perf_counter()
            try:
                model.fit(X)
                elapsed = (time.perf_counter() - t0) * 1000.0
                _, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            peak_mib = peak_bytes / (1024 ** 2)
        else:
            t0 = time.perf_counter()
            model.fit(X)
            elapsed = (time.perf_counter() - t0) * 1000.0
        times_ms.append(round(float(elapsed), 2))
        fitted = model
    median_ms = round(float(np.median(times_ms)), 2)
    return fitted, median_ms, times_ms, round(float(peak_mib), 2)


def benchmark_single_matrix(
    X: np.ndarray,
    k: int = 50,
    n_repeats: int = 3,
) -> dict:
    """Benchmark direct compact SVD and Gram-matrix SVD on matrix X (n, d)."""
    n, d = X.shape
    k_eff = min(k, min(n - 1, d))

    direct, t_dir, all_dir, mem_dir = _time_solver_fit(
        lambda: EigenfacesModel("direct_svd"), X, n_repeats=n_repeats
    )
    direct_err = direct.relative_reconstruction_error(X, k=k_eff, centered=True)

    gram, t_grm, all_grm, mem_grm = _time_solver_fit(
        lambda: EigenfacesModel("gram_svd"), X, n_repeats=n_repeats
    )
    gram_err = gram.relative_reconstruction_error(X, k=k_eff, centered=True)

    def pack(name: str, med: float, runs: list[float], mem: float, err: float, orth: float) -> dict:
        return {
            "median_fit_ms": med,
            "all_fit_ms": runs,
            "traced_peak_mib": mem,
            "theoretical_working_mib": theoretical_working_mib(name, d, n),
            "rel_frob_err_k": round(float(err), 5),
            "excess_frob_err_vs_direct": round(float(err - direct_err), 6),
            "orthogonality_defect_k": float(orth),
        }

    return {
        "n_samples": int(n),
        "n_features": int(d),
        "k": int(k_eff),
        "solvers": {
            "direct_svd": pack("direct_svd", t_dir, all_dir, mem_dir, direct_err, direct.orthogonality_defect(k_eff)),
            "gram_svd": pack("gram_svd", t_grm, all_grm, mem_grm, gram_err, gram.orthogonality_defect(k_eff)),
        },
    }


def run_resolution_scaling(
    X_base: np.ndarray,
    base_shape: tuple[int, int],
    resolutions: Sequence[int] = (32, 64, 96, 128, 160),
    k: int = 50,
    n_repeats: int = 3,
) -> list[dict]:
    """Benchmark solver scaling as image resolution (and pixel count d) increases."""
    rows = []
    for res in resolutions:
        X_res = resample_faces(X_base, base_shape, target_size=int(res))
        entry = benchmark_single_matrix(X_res, k=k, n_repeats=n_repeats)
        entry["resolution"] = f"{res}x{res}"
        rows.append(entry)
    return rows


def run_sample_count_scaling(
    X_pool: np.ndarray,
    sample_counts: Sequence[int],
    k: int = 50,
    n_repeats: int = 3,
    seed: int = 42,
) -> list[dict]:
    """Benchmark solver scaling as sample count n increases at fixed image resolution d."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_pool))
    rows = []
    for n in sample_counts:
        if n > len(X_pool):
            raise ValueError(f"Requested n={n} exceeds pool size {len(X_pool)}.")
        X_sub = X_pool[perm[:n]]
        entry = benchmark_single_matrix(X_sub, k=k, n_repeats=n_repeats)
        rows.append(entry)
    return rows
