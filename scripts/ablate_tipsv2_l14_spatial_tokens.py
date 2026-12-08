"""Validation-only paired ablation of TIPSv2-L/14 native spatial & register tokens (Idea 1).

Strictly follows the locked frozen LinearSVC protocol:
- 434 train / 93 validation (NO test split access)
- Stratified 5-fold CV (seed 42) on 434 train samples to select C in [1e-4 .. 100]
- Refit on 434 train samples, evaluate once on 93 validation samples
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import subprocess
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


C_GRID = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]


def l2(x: np.ndarray) -> np.ndarray:
    return normalize(x.astype(np.float64), norm="l2")


def concat_weighted(blocks: list[tuple[np.ndarray, float]]) -> np.ndarray:
    parts = [l2(arr) * float(w) for arr, w in blocks]
    return l2(np.concatenate(parts, axis=1))


def build_representations(cls: np.ndarray, reg: np.ndarray, patches_f16: np.ndarray) -> dict[str, tuple[str, np.ndarray]]:
    # patches_f16: (N, 1024, 1024) -> grid (N, 32, 32, 1024)
    n = cls.shape[0]
    p = patches_f16.astype(np.float32)
    grid = p.reshape(n, 32, 32, -1)

    reg_mean = reg.mean(axis=1)  # (N, 1024)
    p_mean = p.mean(axis=1)
    p_max = p.max(axis=1)
    p_std = p.std(axis=1)

    # Center 16x16 vs outer 8-patch border ring (for Bai furniture center motif + decorative border)
    center_mask = np.zeros((32, 32), dtype=bool)
    center_mask[8:24, 8:24] = True
    border_mask = ~center_mask
    center_mean = grid[:, center_mask, :].mean(axis=1)
    border_mean = grid[:, border_mask, :].mean(axis=1)
    cb_diff = center_mean - border_mean

    # 2x2 spatial quadrants (16x16 each)
    q00 = grid[:, :16, :16, :].mean(axis=(1, 2))
    q01 = grid[:, :16, 16:, :].mean(axis=(1, 2))
    q10 = grid[:, 16:, :16, :].mean(axis=(1, 2))
    q11 = grid[:, 16:, 16:, :].mean(axis=(1, 2))

    # GeM-like power pooling (p=3 on ReLU/abs magnitude or signed power) -> simple L2-normed patch top-k average
    # Top-64 highest-norm patch tokens (focuses on carved foreground strokes, ignores blank background)
    p_norms = np.linalg.norm(p, axis=2)  # (N, 1024)
    top_idx = np.argpartition(p_norms, -128, axis=1)[:, -128:]
    fg_mean = np.take_along_axis(p, top_idx[:, :, None], axis=1).mean(axis=1)

    return {
        "A0_cls_only_baseline": (
            "CLS only (1024D baseline)",
            l2(cls),
        ),
        "A1_cls_plus_reg": (
            "CLS + Register/2nd-CLS mean (2048D, equal weight)",
            concat_weighted([(cls, 1.0), (reg_mean, 1.0)]),
        ),
        "A1b_cls_plus_reg_w05": (
            "CLS + 0.5*Register/2nd-CLS mean (2048D)",
            concat_weighted([(cls, 1.0), (reg_mean, 0.5)]),
        ),
        "A2_cls_plus_patch_mean": (
            "CLS + Patch mean (2048D, equal weight)",
            concat_weighted([(cls, 1.0), (p_mean, 1.0)]),
        ),
        "A3_cls_plus_patch_mean_max": (
            "CLS + Patch mean + Patch max (3072D, equal weight)",
            concat_weighted([(cls, 1.0), (p_mean, 1.0), (p_max, 1.0)]),
        ),
        "A3b_cls_plus_patch_mean_max_w05": (
            "CLS + 0.5*Patch mean + 0.5*Patch max (3072D)",
            concat_weighted([(cls, 1.0), (p_mean, 0.5), (p_max, 0.5)]),
        ),
        "A4_cls_plus_patch_mean_std": (
            "CLS + Patch mean + Patch std (3072D, spatial diversity)",
            concat_weighted([(cls, 1.0), (p_mean, 1.0), (p_std, 1.0)]),
        ),
        "A4b_cls_plus_patch_mean_std_w05": (
            "CLS + 0.5*Patch mean + 0.5*Patch std (3072D)",
            concat_weighted([(cls, 1.0), (p_mean, 0.5), (p_std, 0.5)]),
        ),
        "A5_center_border": (
            "CLS + Center(16x16) + Border(ring) + (Center-Border) (4096D)",
            concat_weighted([(cls, 1.0), (center_mean, 0.5), (border_mean, 0.5), (cb_diff, 0.5)]),
        ),
        "A6_spp_2x2": (
            "CLS + 2x2 Quadrant Means (5120D, w=0.5 each)",
            concat_weighted([(cls, 1.0), (q00, 0.5), (q01, 0.5), (q10, 0.5), (q11, 0.5)]),
        ),
        "A7_cls_plus_fg_top128": (
            "CLS + Foreground Top-128 high-norm patch mean (2048D)",
            concat_weighted([(cls, 1.0), (fg_mean, 0.5)]),
        ),
        "A8_cls_reg_patch_std_cb": (
            "CLS + 0.5*(Reg + PatchStd + Center + Border) (5120D)",
            concat_weighted([(cls, 1.0), (reg_mean, 0.5), (p_std, 0.5), (center_mean, 0.5), (border_mean, 0.5)]),
        ),
    }


def make_svc(c_val: float) -> LinearSVC:
    return LinearSVC(
        C=c_val,
        penalty="l2",
        loss="squared_hinge",
        dual="auto",
        class_weight=None,
        max_iter=20000,
        tol=1e-4,
        random_state=42,
    )


def evaluate_variant(
    x_all: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    categories: list[str],
) -> dict:
    x_train, y_train = x_all[train_idx], labels[train_idx]
    x_val, y_val = x_all[val_idx], labels[val_idx]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_rows = []
    best_c = None
    best_cv = -1.0
    warnings.simplefilter("error", ConvergenceWarning)

    for c_val in C_GRID:
        fold_scores = []
        for tr, va in skf.split(x_train, y_train):
            clf = make_svc(c_val)
            clf.fit(x_train[tr], y_train[tr])
            pred = clf.predict(x_train[va])
            fold_scores.append(float(f1_score(y_train[va], pred, average="macro", zero_division=0)))
        mean_f1 = float(np.mean(fold_scores))
        std_f1 = float(np.std(fold_scores, ddof=1))
        cv_rows.append({"C": c_val, "mean_macro_f1": mean_f1, "sample_std": std_f1})
        if mean_f1 > best_cv + 1e-12:
            best_cv = mean_f1
            best_c = c_val

    clf = make_svc(best_c)
    clf.fit(x_train, y_train)
    val_pred = clf.predict(x_val)
    details = classification_report(
        y_val, val_pred, labels=list(range(len(categories))), target_names=categories, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_val, val_pred, labels=list(range(len(categories)))).tolist()
    return {
        "feature_dim": int(x_all.shape[1]),
        "selected_C": best_c,
        "train_cv_macro_f1": best_cv,
        "val_accuracy": float(accuracy_score(y_val, val_pred)),
        "val_macro_precision": float(details["macro avg"]["precision"]),
        "val_macro_recall": float(details["macro avg"]["recall"]),
        "val_macro_f1": float(details["macro avg"]["f1-score"]),
        "val_correct": int(np.sum(val_pred == y_val)),
        "val_per_class_f1": {cat: float(details[cat]["f1-score"]) for cat in categories},
        "val_confusion_matrix": cm,
        "cv_curve": cv_rows,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, help="Relative path to tipsv2_l14_all_tokens_*.npz")
    args = parser.parse_args()

    cache_path = root / args.cache
    with np.load(cache_path, allow_pickle=False) as data:
        cls_tokens = data["cls_tokens"]
        register_tokens = data["register_tokens"]
        patch_tokens = data["patch_tokens"]
        labels = data["labels"]
        categories = [str(c) for c in data["categories"].tolist()]
        train_idx = data["train_idx"]
        val_idx = data["val_idx"]

    reps = build_representations(cls_tokens, register_tokens, patch_tokens)
    results = []
    print(f"{'Variant':<34} | {'Dim':>5} | {'C':>5} | {'Train-CV':>8} | {'Val-F1':>8} | {'Acc':>6} | {'Animal':>6} | {'Combin':>6}")
    print("-" * 105)
    for name, (desc, x_all) in reps.items():
        res = evaluate_variant(x_all, labels, train_idx, val_idx, categories)
        res["variant"] = name
        res["description"] = desc
        results.append(res)
        print(
            f"{name:<34} | {res['feature_dim']:>5} | {res['selected_C']:>5g} | "
            f"{res['train_cv_macro_f1']:>8.6f} | {res['val_macro_f1']:>8.6f} | "
            f"{res['val_correct']:>2}/93 | {res['val_per_class_f1']['animal']:>6.4f} | "
            f"{res['val_per_class_f1']['combined']:>6.4f}",
            flush=True,
        )

    now = datetime.now(timezone(timedelta(hours=8)))
    stamp = now.strftime("%Y%m%d_%H%M%S_%f")
    git = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    report = {
        "timestamp": now.isoformat(),
        "status": "tipsv2_l14_spatial_token_ablation_validation_only",
        "cache_relative": args.cache,
        "code_commit": git.stdout.strip() if git.returncode == 0 else None,
        "sklearn_version": sklearn.__version__,
        "test_evaluated": False,
        "backbone_parameter_updates": 0,
        "categories": categories,
        "results": results,
    }
    out_path = root / "logs" / f"tipsv2_l14_spatial_ablation_val_{stamp}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nTest evaluated: False")
    print("Saved report:", out_path)


if __name__ == "__main__":
    main()
