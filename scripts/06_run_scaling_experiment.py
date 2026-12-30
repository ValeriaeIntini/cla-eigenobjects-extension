"""Computational scaling benchmark comparing direct compact SVD and Gram-matrix SVD.

Benchmarks the two exact solvers across:
  1. Resolution scaling (d from 1,024 to 25,600 at fixed n=320 Olivetti dev faces).
  2. Sample-count scaling (n from 120 to 3,500 at fixed d on LFW faces, crossing n = d).

Outputs:
  - results/scaling_benchmark.json
  - figures/scaling_runtime.png
  - figures/scaling_diagnostics.png
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings(
    "ignore", category=RuntimeWarning, message=".*encountered in matmul.*"
)

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_lfw, load_olivetti, make_stratified_split
from src.scaling import (
    SOLVER_LABELS,
    collect_hardware_info,
    make_synthetic_face_like_matrix,
    run_resolution_scaling,
    run_sample_count_scaling,
)


def plot_scaling_benchmark(
    res_rows: list[dict],
    sample_rows: list[dict],
    sample_source_label: str,
    runtime_path: Path,
    diagnostics_path: Path,
) -> None:
    """Plot runtime and memory/orthogonality diagnostics for direct and Gram SVD."""
    solvers = list(SOLVER_LABELS.keys())
    colors = {
        "direct_svd": "#1F77B4",
        "gram_svd": "#FF7F0E",
    }
    markers = {
        "direct_svd": "o",
        "gram_svd": "s",
    }

    runtime_fig, (ax_res, ax_n) = plt.subplots(1, 2, figsize=(12.4, 4.5))

    # 1. Resolution scaling (d vs fit time)
    ds = [row["n_features"] for row in res_rows]
    for s in solvers:
        ts = [row["solvers"][s]["median_fit_ms"] for row in res_rows]
        ax_res.loglog(ds, ts, marker=markers[s], lw=2.0, ms=6, color=colors[s], label=SOLVER_LABELS[s])
    ax_res.set_title(f"Resolution Scaling (n={res_rows[0]['n_samples']} Olivetti Dev Faces)")
    ax_res.set_xlabel("Number of pixels d (log scale)")
    ax_res.set_ylabel("Median fit time, ms (log scale)")
    ax_res.grid(True, which="both", alpha=0.25)

    # 2. Sample-count scaling (n vs fit time)
    ns = [row["n_samples"] for row in sample_rows]
    d_fixed = sample_rows[0]["n_features"]
    for s in solvers:
        ts = [row["solvers"][s]["median_fit_ms"] for row in sample_rows]
        ax_n.loglog(ns, ts, marker=markers[s], lw=2.0, ms=6, color=colors[s], label=SOLVER_LABELS[s])
    if min(ns) <= d_fixed <= max(ns):
        ax_n.axvline(d_fixed, color="crimson", ls="--", lw=1.1, alpha=0.7)
        ax_n.text(
            d_fixed * 0.94,
            ax_n.get_ylim()[0] * 1.5,
            f"n = d = {d_fixed}",
            rotation=90,
            ha="right",
            va="bottom",
            fontsize=8.5,
            color="crimson",
        )
    ax_n.set_title(f"Sample-Count Scaling ({sample_source_label}, d={d_fixed})")
    ax_n.set_xlabel("Number of face photos n (log scale)")
    ax_n.set_ylabel("Median fit time, ms (log scale)")
    ax_n.grid(True, which="both", alpha=0.25)

    handles, labels = ax_res.get_legend_handles_labels()
    runtime_fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9.5)
    runtime_fig.tight_layout(rect=(0, 0.08, 1, 1))
    runtime_fig.savefig(runtime_path, dpi=160)
    plt.close(runtime_fig)

    diagnostics_fig, (ax_mem, ax_orth) = plt.subplots(1, 2, figsize=(12.4, 4.5))

    # 3. Traced peak Python allocation vs sample count n
    for s in solvers:
        mems = [row["solvers"][s]["traced_peak_mib"] for row in sample_rows]
        ax_mem.plot(ns, mems, marker=markers[s], lw=2.0, ms=6, color=colors[s], label=SOLVER_LABELS[s])
    ax_mem.set_title(f"Traced Peak Python Allocation vs. Sample Count (d={d_fixed})")
    ax_mem.set_xlabel("Number of face photos n")
    ax_mem.set_ylabel("Peak traced allocation (MiB)")
    ax_mem.grid(True, alpha=0.3)

    # 4. Orthogonality defect on the leading k components across sample count
    for s in solvers:
        orths = [max(row["solvers"][s]["orthogonality_defect_k"], 1e-16) for row in sample_rows]
        ax_orth.semilogy(ns, orths, marker=markers[s], lw=2.0, ms=6, color=colors[s], label=SOLVER_LABELS[s])
    ax_orth.set_title(f"Orthogonality Defect of Leading k={sample_rows[0]['k']} Eigenfaces")
    ax_orth.set_xlabel("Number of face photos n")
    ax_orth.set_ylabel(r"Orthogonality defect $\|I_k - U_k^T U_k\|_2$ (log)")
    ax_orth.set_ylim(1e-16, 1e-11)
    ax_orth.grid(True, which="both", alpha=0.25)

    diagnostics_fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9.5)
    diagnostics_fig.tight_layout(rect=(0, 0.08, 1, 1))
    diagnostics_fig.savefig(diagnostics_path, dpi=160)
    plt.close(diagnostics_fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-source",
        choices=["lfw", "synthetic"],
        default="lfw",
        help="Dataset for sample-count scaling (default: lfw; use synthetic for offline runs).",
    )
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    hw = collect_hardware_info()

    # Axis 1: Olivetti development faces across increasing resolutions
    olivetti = load_olivetti()
    split = make_stratified_split(olivetti, seed=args.seed)
    resolutions = (32, 64, 96, 128, 160)
    print(f"Running resolution scaling on Olivetti dev (n={len(split.X_dev)}) for {resolutions}...")
    res_rows = run_resolution_scaling(
        split.X_dev,
        olivetti.image_shape,
        resolutions=resolutions,
        k=args.k,
        n_repeats=args.repeats,
    )

    # Axis 2: Sample-count scaling on real LFW faces (or synthetic fallback)
    if args.sample_source == "lfw":
        lfw = load_lfw(min_faces_per_person=1, resize=0.5)
        sample_counts = (120, 240, 500, 1000, 2000, 3500)
        sample_source_label = f"LFW ({lfw.image_shape[0]}x{lfw.image_shape[1]})"
        print(f"Running sample-count scaling on {sample_source_label} for n={sample_counts}...")
        sample_rows = run_sample_count_scaling(
            lfw.X, sample_counts=sample_counts, k=args.k, n_repeats=args.repeats, seed=args.seed
        )
    else:
        sample_counts = (120, 240, 500, 1000, 2000)
        sample_source_label = "Synthetic face-spectrum (d=2048)"
        print(f"Running sample-count scaling on {sample_source_label} for n={sample_counts}...")
        X_syn = make_synthetic_face_like_matrix(n=max(sample_counts), d=2048, seed=args.seed)
        sample_rows = run_sample_count_scaling(
            X_syn, sample_counts=sample_counts, k=args.k, n_repeats=args.repeats, seed=args.seed
        )

    rss_end_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    hw["process_max_rss_mib_at_end"] = round(
        float(rss_end_raw / (1024 ** 2) if sys.platform == "darwin" else rss_end_raw / 1024.0), 2
    )

    runtime_path = FIG_DIR / "scaling_runtime.png"
    diagnostics_path = FIG_DIR / "scaling_diagnostics.png"
    plot_scaling_benchmark(res_rows, sample_rows, sample_source_label, runtime_path, diagnostics_path)

    payload = {
        "hardware_and_environment": hw,
        "parameters": {
            "k": args.k,
            "n_repeats": args.repeats,
            "seed": args.seed,
            "sample_source": sample_source_label,
        },
        "resolution_scaling_olivetti_dev": res_rows,
        "sample_count_scaling": sample_rows,
    }
    out_json = RESULTS_DIR / "scaling_benchmark.json"
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"\n=== Resolution Scaling (n=320, k={args.k}) ===")
    print(f"  {'Res':>7s} {'d':>7s} | {'direct ms':>9s} {'gram ms':>9s} | {'direct MiB':>10s} {'gram MiB':>10s}")
    for row in res_rows:
        s = row["solvers"]
        print(
            f"  {row['resolution']:>7s} {row['n_features']:7d} | "
            f"{s['direct_svd']['median_fit_ms']:9.2f} {s['gram_svd']['median_fit_ms']:9.2f} | "
            f"{s['direct_svd']['traced_peak_mib']:10.2f} {s['gram_svd']['traced_peak_mib']:10.2f}"
        )

    print(f"\n=== Sample-Count Scaling ({sample_source_label}, k={args.k}) ===")
    print(f"  {'n':>7s} {'d':>7s} | {'direct ms':>9s} {'gram ms':>9s} | {'direct MiB':>10s} {'gram MiB':>10s} | gram_orth")
    for row in sample_rows:
        s = row["solvers"]
        print(
            f"  {row['n_samples']:7d} {row['n_features']:7d} | "
            f"{s['direct_svd']['median_fit_ms']:9.2f} {s['gram_svd']['median_fit_ms']:9.2f} | "
            f"{s['direct_svd']['traced_peak_mib']:10.2f} {s['gram_svd']['traced_peak_mib']:10.2f} | "
            f"{s['gram_svd']['orthogonality_defect_k']:.2e}"
        )

    print(f"\nSaved {out_json}, {runtime_path}, and {diagnostics_path}.")


if __name__ == "__main__":
    main()
