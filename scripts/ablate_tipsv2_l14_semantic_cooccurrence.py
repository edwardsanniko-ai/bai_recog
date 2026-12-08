"""Validation-only paired ablation of Idea 2: Text & Dual-Prototype Spatial Element Co-occurrence on TIPSv2-L/14.

Strictly follows the locked frozen LinearSVC protocol:
- 434 train / 93 validation (NO test split access)
- All visual prototypes and scalers are fit strictly inside each training fold (zero leakage)
- Evaluates gains on top of both A0 (CLS baseline) and A4 (CLS + Patch Mean + Patch Std)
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
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC


C_GRID = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]


def l2(x: np.ndarray) -> np.ndarray:
    return normalize(x.astype(np.float64), norm="l2")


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


def extract_cooccurrence_stats(sim_maps: np.ndarray) -> np.ndarray:
    """Extract spatial element co-occurrence statistics from (N, 1024, 5) patch-to-element similarity maps."""
    # sim_maps: (N, M=1024, 5)
    n, m, k = sim_maps.shape
    assert k == 5
    feats = []

    # 1. Per-element spatial response quantiles (25D)
    s_sorted = np.sort(sim_maps, axis=1)  # ascending along patches
    s_max = s_sorted[:, -1, :]
    s_top5 = s_sorted[:, -51:, :].mean(axis=1)   # top ~5% patches (51/1024)
    s_top15 = s_sorted[:, -154:, :].mean(axis=1) # top ~15% patches
    s_mean = sim_maps.mean(axis=1)
    s_std = sim_maps.std(axis=1)
    feats.extend([s_max, s_top5, s_top15, s_mean, s_std])

    # 2. Temperature-sharpened spatial assignment shares, entropy, top1-top2 margin (2 * 8 = 16D)
    for tau in (15.0, 30.0):
        z = (sim_maps - sim_maps.max(axis=2, keepdims=True)) * tau
        probs = np.exp(z)
        probs = probs / (probs.sum(axis=2, keepdims=True) + 1e-12)  # (N, 1024, 5)
        area_share = probs.mean(axis=1)  # (N, 5): fraction of spatial grid assigned to each element
        ent = -np.sum(area_share * np.log(area_share + 1e-12), axis=1, keepdims=True)
        sorted_share = np.sort(area_share, axis=1)
        margin_12 = sorted_share[:, -1:] - sorted_share[:, -2:-1]
        active_cnt = np.sum(area_share > 0.12, axis=1, keepdims=True).astype(np.float64)
        feats.extend([area_share, ent, margin_12, active_cnt])

    # 3. Pairwise spatial co-occurrence across the C(5,2)=10 element pairs (10D)
    s_top10 = s_sorted[:, -102:, :].mean(axis=1)  # (N, 5)
    pairs = []
    for i in range(5):
        for j in range(i + 1, 5):
            pairs.append(np.minimum(s_top10[:, i], s_top10[:, j]))
    feats.append(np.stack(pairs, axis=1))

    # 4. Global top-1 vs top-2 element peak gap & ratio (3D)
    top10_sorted = np.sort(s_top10, axis=1)
    peak_gap = top10_sorted[:, -1:] - top10_sorted[:, -2:-1]
    peak_second = top10_sorted[:, -2:-1]
    peak_third = top10_sorted[:, -3:-2]
    feats.extend([peak_gap, peak_second, peak_third])

    return np.concatenate(feats, axis=1).astype(np.float64)  # 54D


def compute_fold_prototypes(
    cls_tr: np.ndarray,
    y_tr: np.ndarray,
    text_proto5: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Compute (5, 1024) element prototypes strictly from the training fold."""
    if mode == "text":
        return l2(text_proto5)
    vis = np.stack([cls_tr[y_tr == c].mean(axis=0) for c in range(5)], axis=0)
    vis = l2(vis)
    if mode == "visual_proto":
        return vis
    if mode == "dual_proto":
        return l2(vis + 0.5 * l2(text_proto5))
    if mode == "element_svc":
        # Fit a 5-class LinearSVC strictly on single-element samples in the training fold
        mask = y_tr < 5
        clf = make_svc(1.0)
        clf.fit(l2(cls_tr[mask]), y_tr[mask])
        return l2(clf.coef_)
    if mode == "dual_svc":
        mask = y_tr < 5
        clf = make_svc(1.0)
        clf.fit(l2(cls_tr[mask]), y_tr[mask])
        return l2(l2(clf.coef_) + 0.5 * l2(text_proto5))
    raise ValueError(f"Unknown mode: {mode}")


def semantic_attn_pool(patches_l2: np.ndarray, sim_maps: np.ndarray, tau: float = 20.0) -> np.ndarray:
    """Pool (N, 1024, 1024) patches using 5 element spatial attention maps -> (N, 5*1024)."""
    # sim_maps: (N, 1024, 5)
    n = patches_l2.shape[0]
    outs = []
    for k in range(5):
        logits = (sim_maps[:, :, k] - sim_maps[:, :, k].max(axis=1, keepdims=True)) * tau
        w = np.exp(logits)
        w = w / (w.sum(axis=1, keepdims=True) + 1e-12)  # (N, 1024)
        pooled = np.einsum("nm,nmd->nd", w, patches_l2, optimize=True)
        outs.append(l2(pooled))
    return l2(np.concatenate(outs, axis=1))


def evaluate_experiment(
    base_feat: np.ndarray,
    cls_all: np.ndarray,
    patches_l2: np.ndarray,
    text_proto5: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    categories: list[str],
    proto_mode: str | None,
    cooc_weight: float = 0.5,
    use_attn_pool: bool = False,
    attn_weight: float = 0.5,
) -> dict:
    """Run leak-free 5-fold CV C-selection on 434 train samples, refit on 434, evaluate on 93 val."""
    warnings.simplefilter("error", ConvergenceWarning)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_train_full = labels[train_idx]
    y_val = labels[val_idx]

    def build_pair(tr_indices: np.ndarray, ev_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if proto_mode is None:
            return base_feat[tr_indices], base_feat[ev_indices]
        proto = compute_fold_prototypes(cls_all[tr_indices], labels[tr_indices], text_proto5, proto_mode)
        # Compute (N, 1024, 5) similarity maps in float32 for speed
        p_t = proto.astype(np.float32).T
        sim_tr = np.matmul(patches_l2[tr_indices], p_t).astype(np.float64)
        sim_ev = np.matmul(patches_l2[ev_indices], p_t).astype(np.float64)

        parts_tr = [base_feat[tr_indices]]
        parts_ev = [base_feat[ev_indices]]

        if cooc_weight > 0:
            c_tr = extract_cooccurrence_stats(sim_tr)
            c_ev = extract_cooccurrence_stats(sim_ev)
            scaler = StandardScaler()
            c_tr = l2(scaler.fit_transform(c_tr)) * cooc_weight
            c_ev = l2(scaler.transform(c_ev)) * cooc_weight
            parts_tr.append(c_tr)
            parts_ev.append(c_ev)

        if use_attn_pool:
            a_tr = semantic_attn_pool(patches_l2[tr_indices], sim_tr) * attn_weight
            a_ev = semantic_attn_pool(patches_l2[ev_indices], sim_ev) * attn_weight
            parts_tr.append(a_tr)
            parts_ev.append(a_ev)

        return l2(np.concatenate(parts_tr, axis=1)), l2(np.concatenate(parts_ev, axis=1))

    # Precompute fold matrices once across C_GRID (prototypes don't depend on C!)
    folds_data = []
    for tr_rel, va_rel in skf.split(train_idx, y_train_full):
        tr_abs = train_idx[tr_rel]
        va_abs = train_idx[va_rel]
        x_tr, x_va = build_pair(tr_abs, va_abs)
        folds_data.append((x_tr, labels[tr_abs], x_va, labels[va_abs]))

    best_c, best_cv = None, -1.0
    for c_val in C_GRID:
        scores = []
        for x_tr, y_tr, x_va, y_va in folds_data:
            clf = make_svc(c_val)
            clf.fit(x_tr, y_tr)
            pred = clf.predict(x_va)
            scores.append(float(f1_score(y_va, pred, average="macro", zero_division=0)))
        mean_f1 = float(np.mean(scores))
        if mean_f1 > best_cv + 1e-12:
            best_cv = mean_f1
            best_c = c_val

    x_tr_full, x_val_eval = build_pair(train_idx, val_idx)
    clf = make_svc(best_c)
    clf.fit(x_tr_full, y_train_full)
    val_pred = clf.predict(x_val_eval)
    details = classification_report(
        y_val, val_pred, labels=list(range(len(categories))), target_names=categories, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_val, val_pred, labels=list(range(len(categories)))).tolist()
    return {
        "feature_dim": int(x_tr_full.shape[1]),
        "selected_C": best_c,
        "train_cv_macro_f1": best_cv,
        "val_accuracy": float(accuracy_score(y_val, val_pred)),
        "val_macro_precision": float(details["macro avg"]["precision"]),
        "val_macro_recall": float(details["macro avg"]["recall"]),
        "val_macro_f1": float(details["macro avg"]["f1-score"]),
        "val_correct": int(np.sum(val_pred == y_val)),
        "val_per_class_f1": {cat: float(details[cat]["f1-score"]) for cat in categories},
        "val_confusion_matrix": cm,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-cache", default="cache/tipsv2_l14_all_tokens_20261208_141001_812011.npz")
    parser.add_argument("--text-cache", default="cache/tipsv2_l14_text_prototypes.npz")
    args = parser.parse_args()

    with np.load(root / args.token_cache, allow_pickle=False) as data:
        cls_tokens = data["cls_tokens"]
        patch_tokens = data["patch_tokens"].astype(np.float32)
        labels = data["labels"]
        categories = [str(c) for c in data["categories"].tolist()]
        train_idx = data["train_idx"]
        val_idx = data["val_idx"]

    with np.load(root / args.text_cache, allow_pickle=False) as tdata:
        text_proto5 = tdata["prototypes_elem5"].astype(np.float64)

    # Pre-L2-normalize patches in float32 once
    norms = np.linalg.norm(patch_tokens, axis=2, keepdims=True)
    patches_l2 = patch_tokens / np.maximum(norms, 1e-12)

    # Base representations: A0 (CLS) and A4 (CLS + Patch Mean + Patch Std)
    a0 = l2(cls_tokens)
    p_mean = patch_tokens.mean(axis=1)
    p_std = patch_tokens.std(axis=1)
    a4 = l2(np.concatenate([l2(cls_tokens), l2(p_mean), l2(p_std)], axis=1))

    specs = [
        ("A0_cls_only", a0, None, 0.0, False, 0.0, "Baseline: CLS only (1024D)"),
        ("A0+B1_text_cooc_w03", a0, "text", 0.3, False, 0.0, "CLS + Text-guided spatial co-occurrence (w=0.3)"),
        ("A0+B1_text_cooc_w05", a0, "text", 0.5, False, 0.0, "CLS + Text-guided spatial co-occurrence (w=0.5)"),
        ("A0+B2_vis_proto_cooc_w05", a0, "visual_proto", 0.5, False, 0.0, "CLS + Fold-safe visual-proto spatial co-occurrence"),
        ("A0+B3_dual_proto_cooc_w05", a0, "dual_proto", 0.5, False, 0.0, "CLS + Dual (Text+Visual) spatial co-occurrence"),
        ("A0+B4_elem_svc_cooc_w05", a0, "element_svc", 0.5, False, 0.0, "CLS + Fold-safe 5-element probe spatial co-occurrence"),
        ("A0+B5_dual_svc_cooc_w05", a0, "dual_svc", 0.5, False, 0.0, "CLS + Dual (Text+5-element probe) spatial co-occurrence"),
        ("A4_cls_mean_std", a4, None, 0.0, False, 0.0, "Idea 1 Best: CLS + Patch Mean + Patch Std (3072D)"),
        ("A4+B1_text_cooc_w03", a4, "text", 0.3, False, 0.0, "A4 + Text spatial co-occurrence (w=0.3)"),
        ("A4+B1_text_cooc_w05", a4, "text", 0.5, False, 0.0, "A4 + Text spatial co-occurrence (w=0.5)"),
        ("A4+B2_vis_proto_cooc_w03", a4, "visual_proto", 0.3, False, 0.0, "A4 + Visual-proto spatial co-occurrence (w=0.3)"),
        ("A4+B3_dual_proto_cooc_w03", a4, "dual_proto", 0.3, False, 0.0, "A4 + Dual-proto spatial co-occurrence (w=0.3)"),
        ("A4+B4_elem_svc_cooc_w03", a4, "element_svc", 0.3, False, 0.0, "A4 + 5-element probe spatial co-occurrence (w=0.3)"),
        ("A4+B5_dual_svc_cooc_w03", a4, "dual_svc", 0.3, False, 0.0, "A4 + Dual-SVC spatial co-occurrence (w=0.3)"),
        ("A4+B6_text_attn_pool", a4, "text", 0.3, True, 0.5, "A4 + Text spatial co-occurrence + Text-guided patch attn pool"),
        ("A4+B7_dual_attn_pool", a4, "dual_proto", 0.3, True, 0.5, "A4 + Dual spatial co-occurrence + Dual-guided patch attn pool"),
    ]

    results = []
    print(f"{'Variant':<28} | {'Dim':>5} | {'C':>5} | {'Train-CV':>8} | {'Val-F1':>8} | {'Acc':>6} | {'Animal':>6} | {'Combin':>6}")
    print("-" * 100)
    for name, base, mode, cw, uap, aw, desc in specs:
        res = evaluate_experiment(
            base, cls_tokens, patches_l2, text_proto5, labels, train_idx, val_idx, categories,
            proto_mode=mode, cooc_weight=cw, use_attn_pool=uap, attn_weight=aw,
        )
        res["variant"] = name
        res["description"] = desc
        results.append(res)
        print(
            f"{name:<28} | {res['feature_dim']:>5} | {res['selected_C']:>5g} | "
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
        "status": "tipsv2_l14_idea2_semantic_cooccurrence_ablation_val_only",
        "token_cache": args.token_cache,
        "text_cache": args.text_cache,
        "code_commit": git.stdout.strip() if git.returncode == 0 else None,
        "sklearn_version": sklearn.__version__,
        "test_evaluated": False,
        "backbone_parameter_updates": 0,
        "categories": categories,
        "results": results,
    }
    out_path = root / "logs" / f"tipsv2_l14_idea2_cooccurrence_val_{stamp}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nTest evaluated: False")
    print("Saved report:", out_path)


if __name__ == "__main__":
    main()
