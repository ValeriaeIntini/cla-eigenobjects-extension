# CLA Project 8: Face Recognition with Eigenfaces

Repository for Project 8 from the Computational Linear Algebra for Large-Scale Problems (02TWYYH / 02TWYWS) Project Handbook.

## Research Question

How many principal components are needed for accurate face recognition, and how does the nature of the retained components influence recognition robustness?

## Pipeline Overview

- **M1 (Data & split):** Stratify **Olivetti Faces (AT&T / ORL)** into 320 development photos and 80 held-out test photos (400 aligned 64x64 grayscale faces, 10 per subject across 40 subjects).
- **M2 (Eigenfaces & solvers):** Fit compact SVD on the 240 training photos of the first development fold for the mean face and leading eigenfaces, and compare two exact solvers verified against `scikit-learn` PCA:
  - `direct_svd`: compact SVD of $A_c \in \mathbb{R}^{d \times n}$ via `numpy.linalg.svd`.
  - `gram_svd`: Turk & Pentland snapshot method via symmetric eigendecomposition (`numpy.linalg.eigh`) of the smaller Gram matrix ($A_c^T A_c$ when $d \ge n$, or $A_c A_c^T$ when $d < n$).
  - **Gram eigenvalue threshold:** Modes with $\gamma_j \le 10^{-12} \gamma_1$ are discarded. Since $\sigma_j = \sqrt{\gamma_j}$, this removes all singular values with $\sigma_j \le 10^{-6}\sigma_1$, filtering out the centering null mode on well-conditioned data while also dropping genuine tail modes when $\kappa(A_c) > 10^6$.
  - **Synthetic ill-conditioning sweep (`results/gram_conditioning_sweep.json`):** Compares `direct_svd` and `gram_svd` on zero-mean synthetic matrices ($d=200$, $n=40$, 39 active modes) with geometric decay $\kappa \in \{10^2, 10^4, 10^6, 10^8\}$, demonstrating $O(\varepsilon \kappa^2)$ orthogonality loss and tail-mode truncation in Gram SVD (29/39 modes retained at $\kappa = 10^8$).
- **M3 (Reconstruction):** Evaluate singular-value decay, cumulative explained variance, and training vs. validation relative Frobenius reconstruction error on the first development fold.
- **M4 (Recognition & rank selection):** Select $k$ by four-fold stratified CV on development data (breaking ties toward smaller $k$) for standard Eigenfaces and Drop-3 Eigenfaces, refit on all 320 development photos, and score on the 80 test photos alongside raw-pixel 1-NN and 80/90/95/99% variance-retention rules.
  - Clean test accuracy: **91.25%** (73/80) for Standard ($k=40$) and Drop-3 ($k=30$), vs. **92.50%** (74/80) for 4,096-pixel 1-NN.
- **M5 (Robustness & training count):**
  - Sweep horizontal lighting strength and eye-band height fraction from `0.0` to `0.7` in steps of `0.1` on the 80 test photos without refitting (`scripts/03_run_m5_m6_template.py`). At lighting strength `0.3`, accuracy is **16.25%** (Standard) vs. **83.75%** (Drop-3).
  - Run nested training-count subsets of 2–6 photos per subject across 5 seeds x 4 folds on development data (`scripts/04_training_sample_count.py`), refitting PCA and 1-NN fresh on every subset.
- **M6 (Component interpretation, ablation, and errors — `scripts/05_run_m6_analysis.py`):**
  - Inspect all 9 unique clean test failures (5 shared, 2 Standard-only, 2 Drop-3-only) and export Test #8 as the single-case report figure.
  - On the 320 development photos, PC 1 correlates $r=+0.99$ with global brightness ($\eta^2=82.3\%$), PC 2 correlates $r=-0.94$ with left-right contrast ($\eta^2=46.9\%$), and PC 3 correlates $r=+0.72$ with top-bottom contrast ($\eta^2=78.4\%$).
  - Run matched-rank repeated development CV ablation ($k \in \{30, 40\}$, `drop_first` $\in \{0, 1, 2, 3, 5\}$, 5 seeds x 4 folds): at $k=40$ under lighting strength `0.3`, accuracy rises from **18.8%** ($s=0$) to **80.1%** ($s=2$).
- **Computational scaling (`scripts/06_run_scaling_experiment.py`):**
  - Compare `direct_svd` and `gram_svd` on resolution scaling ($32\times 32$ to $160\times 160$, $n=320$ Olivetti dev faces) and sample-count scaling ($n=120$ to $3{,}500$, $62\times 47$ LFW faces, $d=2{,}914$, crossing $n=d$).
  - Report median fit time over 3 fits, peak Python-allocator memory (`tracemalloc`), analytical `float64` matrix footprint, rank-50 reconstruction error, and orthogonality defect.

## Code Structure

| File | Role |
|---|---|
| `src/data.py` | Dataset loaders (Olivetti, LFW), stratified split and CV folds, lighting ramp, and eye-band occlusion. |
| `src/eigenfaces.py` | Centering, `direct_svd` and `gram_svd` solvers, projection, reconstruction, variance rules, and orthogonality defect. |
| `src/classifiers.py` | Pure-NumPy Euclidean 1-NN classifier with squared-norm distance formula, negative-roundoff clamp, and exact zero self-distance. |
| `src/recognition.py` | Saved M4 model bundle (`FittedRecognizer`, `M4ModelBundle`) reused in M5 and M6 without refitting. |
| `src/m6_analysis.py` | Image proxies, one-way ANOVA $\eta^2$, clean/lighting error overlap, and matched-rank repeated-CV ablation. |
| `src/solver_benchmark.py` | Single-fold solver comparison (including `scikit-learn` verification) and synthetic ill-conditioning sweep. |
| `src/scaling.py` | Resolution and sample-count scaling harness (`direct_svd` vs. `gram_svd`) and hardware/memory recording. |
| `src/eigenfaces_plots.py` | Plotting helpers for M2, M3, and M4 figures. |

## Reproducibility Notes

- **Seeds:** Split seed is `42`; repeated CV studies (training count and matched-rank ablation) use seeds `42..46`.
- **Archived scaling environment:** The runtime and memory tables and Figure 8 in `report/main.tex` come from the `direct_svd` and `gram_svd` measurements recorded on macOS 15.6.1 (10-core Apple Silicon arm64), Python 3.9.6, NumPy 2.0.2 (Apple Accelerate BLAS/LAPACK), SciPy 1.13.1, and scikit-learn 1.6.1 (archived in commit `10ca37d:results/scaling_benchmark.json`).
- **Memory measurement limitations:** Peak allocations reported in the scaling tables use Python's `tracemalloc` during the first fit of each configuration. `tracemalloc` tracks allocations going through Python's memory allocator and does not capture internal scratch buffers allocated directly inside C/LAPACK routines; OS-reported process high-water RSS and analytical `float64` working-matrix estimates are recorded separately in `results/scaling_benchmark.json`.
- **Report build:** Run `latexmk -pdf main.tex` inside `report/` (figures tracked in `report/figures/`).

Software references: [NumPy](https://doi.org/10.1038/s41586-020-2649-2), [SciPy](https://doi.org/10.1038/s41592-019-0686-2), [Matplotlib](https://doi.org/10.1109/MCSE.2007.55), and Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12 (2011), 2825–2830.

## How to Run

Use a virtual environment and an internet connection on the first run so Olivetti and LFW can download into `data/` (LFW is ~233 MB; subsequent runs reuse the cache).

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

# 1. Run all verification tests
python3 tests/test_verification.py
python3 tests/test_m4_m5.py
python3 tests/test_training_sample_count.py
python3 tests/test_m6_and_scaling.py

# 2. Run the full experimental pipeline (M1-M4 must run before M5 and M6)
python3 scripts/02_run_m1_to_m4.py
python3 scripts/03_run_m5_m6_template.py
python3 scripts/04_training_sample_count.py
python3 scripts/05_run_m6_analysis.py
python3 scripts/06_run_scaling_experiment.py --sample-source lfw
```

With Olivetti already cached, `python3 scripts/06_run_scaling_experiment.py --sample-source synthetic` runs offline by substituting a synthetic face-spectrum matrix for LFW.

Generated local artifacts (gitignored under `results/` and `figures/`):
- `results/m1_m4_olivetti_summary.json`, `results/m4_olivetti_models.pkl`, `results/gram_conditioning_sweep.json`
- `figures/m2_mean_and_eigenfaces.png`, `figures/m3_variance_and_reconstruction.png`, `figures/m4_accuracy_vs_k.png`
- `results/m5_olivetti_robustness.json`, `figures/m5_accuracy_vs_perturbation.png`, `figures/m5_perturbations.png`
- `results/m5_olivetti_training_count.json`, `figures/m5_accuracy_vs_training_count.png`
- `results/m6_olivetti_analysis.json`, `figures/m6_misclassifications.png`, `figures/m6_misclassification_report.png`, `figures/m6_component_interpretation.png`, `figures/m6_matched_k_ablation.png`
- `results/scaling_benchmark.json`, `figures/scaling_runtime.png`, `figures/scaling_diagnostics.png`
