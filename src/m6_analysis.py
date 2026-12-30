"""
M6: Misclassification diagnosis, systematic interpretation of leading eigenfaces,
and matched-k repeated-CV ablation for CLA Project 8.
"""

from __future__ import annotations

import numpy as np

from src.classifiers import NearestNeighborClassifier, pairwise_distances
from src.data import add_eye_occlusion, add_left_right_lighting, iter_stratified_cv
from src.eigenfaces import EigenfacesModel
from src.recognition import M4ModelBundle


def compute_image_descriptors(
    X: np.ndarray, image_shape: tuple[int, int]
) -> dict[str, np.ndarray]:
    """
    Compute simple, interpretable physical image proxies for each face photo:
      - global_brightness: mean pixel intensity
      - lr_contrast:       mean(right half) - mean(left half)
      - tb_contrast:       mean(bottom half) - mean(top half)
      - intensity_std:     within-image pixel standard deviation
    """
    h, w = image_shape
    imgs = np.asarray(X, dtype=np.float64).reshape(-1, h, w)
    mid_w = w // 2
    mid_h = h // 2
    return {
        "global_brightness": imgs.mean(axis=(1, 2)),
        "lr_contrast": imgs[:, :, mid_w:].mean(axis=(1, 2)) - imgs[:, :, :mid_w].mean(axis=(1, 2)),
        "tb_contrast": imgs[:, mid_h:, :].mean(axis=(1, 2)) - imgs[:, :mid_h, :].mean(axis=(1, 2)),
        "intensity_std": imgs.std(axis=(1, 2)),
    }


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    x_c = x - x.mean()
    y_c = y - y.mean()
    denom = float(np.linalg.norm(x_c) * np.linalg.norm(y_c))
    if denom <= 1e-15:
        return 0.0
    return float(np.dot(x_c, y_c) / denom)


def compute_anova_eta_squared(values: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """
    Compute one-way ANOVA between-subject variance fraction eta^2 and F-ratio:
      eta^2 = SS_between / SS_total in [0, 1].
    Higher eta^2 means the component separates subjects (identity) rather than
    varying within the same subject (lighting, expression, pose).
    """
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels)
    grand_mean = float(values.mean())
    ss_total = float(np.sum((values - grand_mean) ** 2))
    if ss_total <= 1e-15:
        return 0.0, 0.0

    classes = np.unique(labels)
    ss_between = 0.0
    for c in classes:
        grp = values[labels == c]
        ss_between += len(grp) * (float(grp.mean()) - grand_mean) ** 2
    ss_within = max(ss_total - ss_between, 0.0)
    eta_sq = float(np.clip(ss_between / ss_total, 0.0, 1.0))

    df_between = len(classes) - 1
    df_within = len(values) - len(classes)
    if df_between <= 0 or df_within <= 0 or ss_within <= 1e-15:
        f_ratio = float("inf") if ss_between > 1e-15 else 0.0
    else:
        f_ratio = float((ss_between / df_between) / (ss_within / df_within))
    return eta_sq, f_ratio


def compute_component_diagnostics(
    eigenfaces: EigenfacesModel,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    image_shape: tuple[int, int],
    n_components: int = 20,
) -> dict:
    """
    Quantify what the leading eigenfaces encode strictly on development photos:
      - explained variance ratio per component
      - Pearson correlation with brightness, left-right contrast, top-bottom contrast, std
      - ANOVA eta^2 (identity vs. within-subject nuisance variance fraction)
    """
    m = min(n_components, eigenfaces.max_rank)
    Z = eigenfaces.project(X_dev, k=m, drop_first=0)
    descriptors = compute_image_descriptors(X_dev, image_shape)
    evr = eigenfaces.explained_variance_ratio_[:m]

    components = []
    for idx in range(m):
        scores = Z[:, idx]
        corrs = {
            name: round(_pearson_corr(scores, desc), 4)
            for name, desc in descriptors.items()
        }
        eta_sq, f_ratio = compute_anova_eta_squared(scores, y_dev)
        components.append({
            "pc_index": idx + 1,
            "explained_variance_ratio": round(float(evr[idx]), 5),
            "cumulative_variance_ratio": round(float(np.sum(evr[: idx + 1])), 5),
            "identity_eta_squared": round(eta_sq, 4),
            "anova_f_ratio": round(f_ratio, 3) if np.isfinite(f_ratio) else None,
            "correlations": corrs,
        })

    top3_eta = float(np.mean([c["identity_eta_squared"] for c in components[:3]]))
    mid_eta = float(np.mean([c["identity_eta_squared"] for c in components[3:15]]))
    return {
        "n_dev_images": int(len(y_dev)),
        "n_components_analyzed": m,
        "summary": {
            "top3_explained_variance_ratio": round(float(np.sum(evr[:3])), 4),
            "top3_mean_identity_eta_squared": round(top3_eta, 4),
            "pc4_to_15_mean_identity_eta_squared": round(mid_eta, 4),
        },
        "components": components,
    }


def analyze_misclassifications(
    bundle: M4ModelBundle,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    image_shape: tuple[int, int],
) -> dict:
    """
    Inspect every clean held-out test misclassification of the saved M4 models
    without refitting any basis or classifier.
    """
    dev_desc = compute_image_descriptors(X_dev, image_shape)
    test_desc = compute_image_descriptors(bundle.X_test, image_shape)

    per_model = {}
    error_sets: dict[str, set[int]] = {}
    clean_neighbors = {}

    for name, model in bundle.models.items():
        Z_dev = bundle.eigenfaces.project(X_dev, k=model.k, drop_first=model.drop_first)
        Z_test = bundle.eigenfaces.project(bundle.X_test, k=model.k, drop_first=model.drop_first)
        D = pairwise_distances(Z_test, Z_dev)
        pred_nn_idx = np.argmin(D, axis=1)
        preds = y_dev[pred_nn_idx]
        pred_distances = D[np.arange(len(preds)), pred_nn_idx]
        clean_neighbors[name] = (pred_nn_idx, preds, pred_distances)

        wrong_indices = np.flatnonzero(preds != bundle.y_test)
        error_sets[name] = {int(i) for i in wrong_indices}

        cases = []
        for idx in wrong_indices:
            i = int(idx)
            true_subj = int(bundle.y_test[i])
            pred_train_i = int(pred_nn_idx[i])
            pred_subj = int(y_dev[pred_train_i])
            pred_dist = float(pred_distances[i])

            same_subject_indices = np.flatnonzero(y_dev == true_subj)
            best_true_local = int(np.argmin(D[i, same_subject_indices]))
            true_train_i = int(same_subject_indices[best_true_local])
            true_dist = float(D[i, true_train_i])

            cases.append({
                "test_index": i,
                "true_subject": true_subj,
                "predicted_subject": pred_subj,
                "pred_train_index": pred_train_i,
                "true_train_index": true_train_i,
                "pred_distance": round(pred_dist, 4),
                "true_nearest_distance": round(true_dist, 4),
                "distance_margin": round(true_dist - pred_dist, 4),
                "query_minus_true_nn_brightness": round(
                    float(test_desc["global_brightness"][i] - dev_desc["global_brightness"][true_train_i]), 4
                ),
                "query_minus_true_nn_lr_contrast": round(
                    float(test_desc["lr_contrast"][i] - dev_desc["lr_contrast"][true_train_i]), 4
                ),
            })

        per_model[name] = {
            **model.settings(),
            "n_test": int(len(bundle.y_test)),
            "n_errors": int(len(cases)),
            "accuracy": round(float(1.0 - len(cases) / len(bundle.y_test)), 4),
            "cases": cases,
        }

    # Cross-model error overlap (standard vs drop3)
    model_names = list(bundle.models.keys())
    overlap = {}
    if "pca_1nn_euclidean" in error_sets and "pca_1nn_drop3" in error_sets:
        std_err = error_sets["pca_1nn_euclidean"]
        d3_err = error_sets["pca_1nn_drop3"]
        overlap = {
            "shared_error_test_indices": sorted(std_err & d3_err),
            "standard_only_error_test_indices": sorted(std_err - d3_err),
            "drop3_only_error_test_indices": sorted(d3_err - std_err),
            "all_unique_error_test_indices": sorted(std_err | d3_err),
        }

    # Keep both predictions for each gallery photo, including correct predictions.
    gallery_indices = overlap.get("all_unique_error_test_indices", [])
    for name, (indices, subjects, distances) in clean_neighbors.items():
        per_model[name]["gallery_predictions"] = {
            str(i): {
                "pred_train_index": int(indices[i]),
                "predicted_subject": int(subjects[i]),
                "pred_distance": round(float(distances[i]), 4),
            }
            for i in gallery_indices
        }

    # Also summarize rescue rate under lighting ramp strength=0.30
    X_test_lit = add_left_right_lighting(bundle.X_test, image_shape, strength=0.30)
    lit_error_sets: dict[str, set[int]] = {}
    for name, model in bundle.models.items():
        Z_test_lit = bundle.eigenfaces.project(
            X_test_lit, k=model.k, drop_first=model.drop_first
        )
        preds_lit = model.classifier.predict(Z_test_lit)
        lit_error_sets[name] = {int(i) for i in np.flatnonzero(preds_lit != bundle.y_test)}

    lighting_overlap = {}
    if "pca_1nn_euclidean" in lit_error_sets and "pca_1nn_drop3" in lit_error_sets:
        s_lit = lit_error_sets["pca_1nn_euclidean"]
        d_lit = lit_error_sets["pca_1nn_drop3"]
        lighting_overlap = {
            "lighting_strength": 0.30,
            "standard_errors": len(s_lit),
            "drop3_errors": len(d_lit),
            "rescued_by_drop3": len(s_lit - d_lit),
            "broken_by_drop3": len(d_lit - s_lit),
            "shared_errors": len(s_lit & d_lit),
        }

    return {
        "model_names": model_names,
        "per_model_clean": per_model,
        "clean_error_overlap": overlap,
        "lighting_030_overlap": lighting_overlap,
    }


def run_matched_k_ablation(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    image_shape: tuple[int, int],
    k_values: tuple[int, ...] = (30, 40),
    drop_grid: tuple[int, ...] = (0, 1, 2, 3, 5),
    cv_seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    lighting_strength: float = 0.30,
    occlusion_frac: float = 0.20,
    n_splits: int = 4,
) -> dict:
    """
    Hold the retained dimension k fixed while varying how many leading PCs are
    skipped (drop_first), using repeated stratified CV strictly on development data.
    Evaluates clean, lighting-perturbed, and eye-occluded validation faces.
    """
    conditions = ("clean", "lighting", "eye_occlusion")
    n_folds_total = len(cv_seeds) * n_splits
    max_proj = max(k_values) + max(drop_grid)

    raw_scores = {
        cond: {k: {d: np.zeros(n_folds_total) for d in drop_grid} for k in k_values}
        for cond in conditions
    }

    fold_counter = 0
    for seed in cv_seeds:
        for train_idx, val_idx in iter_stratified_cv(X_dev, y_dev, n_splits=n_splits, seed=seed):
            X_tr, y_tr = X_dev[train_idx], y_dev[train_idx]
            X_va, y_va = X_dev[val_idx], y_dev[val_idx]

            X_va_lit = add_left_right_lighting(X_va, image_shape, strength=lighting_strength)
            X_va_occ = add_eye_occlusion(X_va, image_shape, frac=occlusion_frac)

            ef = EigenfacesModel("direct_svd").fit(X_tr)
            if max_proj > min(ef.max_rank, len(train_idx) - 1):
                raise ValueError(f"Requested k+drop={max_proj} exceeds fold rank {len(train_idx) - 1}.")

            Z_tr_full = ef.project(X_tr, k=max_proj)
            Z_va_by_cond = {
                "clean": ef.project(X_va, k=max_proj),
                "lighting": ef.project(X_va_lit, k=max_proj),
                "eye_occlusion": ef.project(X_va_occ, k=max_proj),
            }

            for k in k_values:
                for drop in drop_grid:
                    cols = slice(drop, drop + k)
                    clf = NearestNeighborClassifier().fit(Z_tr_full[:, cols], y_tr)
                    for cond in conditions:
                        raw_scores[cond][k][drop][fold_counter] = clf.score(
                            Z_va_by_cond[cond][:, cols], y_va
                        )
            fold_counter += 1

    summary = {
        "evaluation_set": "Development-set repeated stratified CV (test set untouched)",
        "cv_seeds": list(cv_seeds),
        "n_splits": n_splits,
        "n_folds_total": n_folds_total,
        "k_values": list(k_values),
        "drop_grid": list(drop_grid),
        "lighting_strength": lighting_strength,
        "occlusion_frac": occlusion_frac,
        "results": {},
    }
    for cond in conditions:
        summary["results"][cond] = {}
        for k in k_values:
            summary["results"][cond][f"k_{k}"] = {
                "mean_accuracy": [
                    round(float(raw_scores[cond][k][d].mean()), 4) for d in drop_grid
                ],
                "std_accuracy": [
                    round(float(raw_scores[cond][k][d].std()), 4) for d in drop_grid
                ],
            }
    return summary
