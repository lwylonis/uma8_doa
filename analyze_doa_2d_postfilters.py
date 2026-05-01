import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from doa_2d_core import ALGORITHMS, GEOMETRIES, wrap_deg


ANALYSIS_DIR = Path("doa_2d_analysis")
OUTPUT_DIR = ANALYSIS_DIR / "postfilter_experiment"
DEFAULT_SESSION_NAMES = ["55cm_final", "76cm_final"]
METHODS = [
    "RAW",
    "BIAS_ONLY",
    "HARMONIC3",
    "MEDIAN5",
    "MEDIAN5_HARMONIC3",
]
METHOD_SHORT_LABELS = {
    "RAW": "RAW",
    "BIAS_ONLY": "BIAS",
    "HARMONIC3": "H3",
    "MEDIAN5": "M5",
    "MEDIAN5_HARMONIC3": "M5+H3",
}
N_FOLDS = 6


def read_csv_rows(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolve_session_dirs(argv):
    if argv:
        session_dirs = [Path(x) for x in argv]
    else:
        session_dirs = [ANALYSIS_DIR / name for name in DEFAULT_SESSION_NAMES]
    session_dirs = [p for p in session_dirs if (p / "estimates.csv").exists()]
    if not session_dirs:
        raise FileNotFoundError("No session folders with estimates.csv were found.")
    return session_dirs


def circular_mean_deg(values_deg):
    vals = np.asarray(values_deg, dtype=float)
    rad = np.deg2rad(vals)
    return float(wrap_deg(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad))))))


def circular_medoid_deg(values_deg):
    vals = np.asarray(values_deg, dtype=float)
    pairwise = np.abs(wrap_deg(vals[:, None] - vals[None, :]))
    idx = int(np.argmin(np.sum(pairwise, axis=1)))
    return float(vals[idx])


def angle_to_unit_vec(angle_deg):
    angle_deg = np.asarray(angle_deg, dtype=float)
    rad = np.deg2rad(angle_deg)
    return np.column_stack((np.cos(rad), np.sin(rad)))


def unit_vec_to_angle(unit_vec):
    angles = np.rad2deg(np.arctan2(unit_vec[:, 1], unit_vec[:, 0]))
    return wrap_deg(angles)


def harmonic_features(angle_deg):
    angle_deg = np.asarray(angle_deg, dtype=float)
    rad = np.deg2rad(angle_deg)
    return np.column_stack(
        (
            np.ones(len(rad)),
            np.cos(rad),
            np.sin(rad),
            np.cos(2.0 * rad),
            np.sin(2.0 * rad),
            np.cos(3.0 * rad),
            np.sin(3.0 * rad),
        )
    )


def fit_bias_only(train_est_deg, train_gt_deg):
    return circular_mean_deg(wrap_deg(np.asarray(train_est_deg) - np.asarray(train_gt_deg)))


def predict_bias_only(model, test_est_deg):
    return wrap_deg(np.asarray(test_est_deg, dtype=float) - float(model))


def fit_harmonic3(train_est_deg, train_gt_deg):
    X = harmonic_features(train_est_deg)
    Y = angle_to_unit_vec(train_gt_deg)
    coeffs, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    return coeffs


def predict_harmonic3(model, test_est_deg):
    X = harmonic_features(test_est_deg)
    Y = X @ model
    norms = np.linalg.norm(Y, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return unit_vec_to_angle(Y / norms)


def compute_metrics(pred_deg, truth_deg):
    pred = np.asarray(pred_deg, dtype=float)
    truth = np.asarray(truth_deg, dtype=float)
    err = wrap_deg(pred - truth)
    abs_err = np.abs(err)
    return {
        "count": int(len(pred)),
        "mean_signed_error_deg": float(np.mean(err)),
        "std_signed_error_deg": float(np.std(err)),
        "mae_deg": float(np.mean(abs_err)),
        "rmse_deg": float(np.sqrt(np.mean(err ** 2))),
        "p95_abs_error_deg": float(np.percentile(abs_err, 95)),
    }


def load_estimate_rows(session_dirs):
    rows = []
    for session_dir in session_dirs:
        session_name = session_dir.name
        for row in read_csv_rows(session_dir / "estimates.csv"):
            rows.append(
                {
                    "session": session_name,
                    "session_dir": str(session_dir),
                    "session_id": row["session_id"],
                    "take_id": int(row["take_id"]),
                    "sample_idx": int(row["sample_idx"]),
                    "ground_truth_deg": float(row["ground_truth_deg"]),
                    "algorithm": row["algorithm"],
                    "geometry": row["geometry"],
                    "estimated_deg": float(row["estimated_deg"]),
                }
            )
    return rows


def attach_median5(rows):
    rows = sorted(rows, key=lambda r: (r["session"], r["ground_truth_deg"], r["sample_idx"]))
    current_key = None
    history = []
    out_rows = []
    for row in rows:
        key = (row["session"], row["ground_truth_deg"])
        if key != current_key:
            history = []
            current_key = key
        history.append(row["estimated_deg"])
        enriched = dict(row)
        enriched["median5_deg"] = circular_medoid_deg(history[-5:])
        out_rows.append(enriched)
    return out_rows


def make_angle_fold_lookup(rows, n_folds=N_FOLDS):
    unique_angles = sorted({float(r["ground_truth_deg"]) for r in rows})
    return {angle: (idx % n_folds) for idx, angle in enumerate(unique_angles)}


def evaluate_combo(rows):
    rows = attach_median5(rows)
    truth = np.asarray([r["ground_truth_deg"] for r in rows], dtype=float)
    fold_lookup = make_angle_fold_lookup(rows)
    fold_ids = np.asarray([fold_lookup[r["ground_truth_deg"]] for r in rows], dtype=int)

    preds = {method: np.zeros(len(rows), dtype=float) for method in METHODS}

    for fold in sorted(set(fold_ids.tolist())):
        train_mask = fold_ids != fold
        test_mask = fold_ids == fold

        train_rows = [r for idx, r in enumerate(rows) if train_mask[idx]]
        test_rows = [r for idx, r in enumerate(rows) if test_mask[idx]]

        train_raw = np.asarray([r["estimated_deg"] for r in train_rows], dtype=float)
        train_med = np.asarray([r["median5_deg"] for r in train_rows], dtype=float)
        train_gt = np.asarray([r["ground_truth_deg"] for r in train_rows], dtype=float)
        test_raw = np.asarray([r["estimated_deg"] for r in test_rows], dtype=float)
        test_med = np.asarray([r["median5_deg"] for r in test_rows], dtype=float)

        preds["RAW"][test_mask] = test_raw
        preds["MEDIAN5"][test_mask] = test_med

        bias_model = fit_bias_only(train_raw, train_gt)
        preds["BIAS_ONLY"][test_mask] = predict_bias_only(bias_model, test_raw)

        harmonic_model = fit_harmonic3(train_raw, train_gt)
        preds["HARMONIC3"][test_mask] = predict_harmonic3(harmonic_model, test_raw)

        median_harmonic_model = fit_harmonic3(train_med, train_gt)
        preds["MEDIAN5_HARMONIC3"][test_mask] = predict_harmonic3(median_harmonic_model, test_med)

    metrics_by_method = {method: compute_metrics(preds[method], truth) for method in METHODS}
    return rows, truth, preds, metrics_by_method


def collect_scope_metrics(scope_name, scope_rows):
    metric_rows = []
    prediction_rows = []
    combo_results = {}

    for geometry in GEOMETRIES:
        for algorithm in ALGORITHMS:
            combo_rows = [
                r
                for r in scope_rows
                if r["geometry"] == geometry and r["algorithm"] == algorithm
            ]
            enriched_rows, truth, preds, metrics_by_method = evaluate_combo(combo_rows)
            combo_results[(algorithm, geometry)] = metrics_by_method

            for method in METHODS:
                metric_row = {
                    "scope": scope_name,
                    "algorithm": algorithm,
                    "geometry": geometry,
                    "method": method,
                }
                metric_row.update(metrics_by_method[method])
                metric_rows.append(metric_row)

            if scope_name == "combined":
                for idx, row in enumerate(enriched_rows):
                    prediction_rows.append(
                        {
                            "scope": scope_name,
                            "session": row["session"],
                            "session_id": row["session_id"],
                            "take_id": row["take_id"],
                            "sample_idx": row["sample_idx"],
                            "ground_truth_deg": row["ground_truth_deg"],
                            "algorithm": algorithm,
                            "geometry": geometry,
                            "raw_estimated_deg": row["estimated_deg"],
                            "median5_deg": row["median5_deg"],
                            "bias_only_pred_deg": float(preds["BIAS_ONLY"][idx]),
                            "harmonic3_pred_deg": float(preds["HARMONIC3"][idx]),
                            "median5_harmonic3_pred_deg": float(preds["MEDIAN5_HARMONIC3"][idx]),
                        }
                    )

    return metric_rows, prediction_rows, combo_results


def sort_metric_rows(rows):
    return sorted(
        rows,
        key=lambda r: (
            r["scope"],
            r["algorithm"],
            r["geometry"],
            METHODS.index(r["method"]),
        ),
    )


def pick_best_method(metric_rows_for_combo):
    return min(
        metric_rows_for_combo,
        key=lambda r: (
            float(r["mae_deg"]),
            float(r["rmse_deg"]),
            float(r["p95_abs_error_deg"]),
            float(r["std_signed_error_deg"]),
            METHODS.index(r["method"]),
        ),
    )


def build_best_by_combo_rows(metric_rows):
    grouped = defaultdict(list)
    for row in metric_rows:
        grouped[(row["scope"], row["algorithm"], row["geometry"])].append(row)

    best_rows = []
    for key in sorted(grouped):
        rows = grouped[key]
        raw_row = next(r for r in rows if r["method"] == "RAW")
        best_row = pick_best_method(rows)
        best_rows.append(
            {
                "scope": key[0],
                "algorithm": key[1],
                "geometry": key[2],
                "best_method": best_row["method"],
                "raw_mae_deg": raw_row["mae_deg"],
                "best_mae_deg": best_row["mae_deg"],
                "mae_improvement_deg": float(raw_row["mae_deg"]) - float(best_row["mae_deg"]),
                "mae_improvement_pct": 100.0
                * (float(raw_row["mae_deg"]) - float(best_row["mae_deg"]))
                / max(float(raw_row["mae_deg"]), 1e-12),
                "raw_rmse_deg": raw_row["rmse_deg"],
                "best_rmse_deg": best_row["rmse_deg"],
                "rmse_improvement_deg": float(raw_row["rmse_deg"]) - float(best_row["rmse_deg"]),
                "rmse_improvement_pct": 100.0
                * (float(raw_row["rmse_deg"]) - float(best_row["rmse_deg"]))
                / max(float(raw_row["rmse_deg"]), 1e-12),
                "raw_p95_abs_error_deg": raw_row["p95_abs_error_deg"],
                "best_p95_abs_error_deg": best_row["p95_abs_error_deg"],
                "p95_improvement_deg": float(raw_row["p95_abs_error_deg"])
                - float(best_row["p95_abs_error_deg"]),
                "raw_std_signed_error_deg": raw_row["std_signed_error_deg"],
                "best_std_signed_error_deg": best_row["std_signed_error_deg"],
                "std_improvement_deg": float(raw_row["std_signed_error_deg"])
                - float(best_row["std_signed_error_deg"]),
            }
        )

    return best_rows


def build_method_summary_rows(metric_rows):
    grouped = defaultdict(list)
    raw_lookup = {}
    best_lookup = {}

    for row in metric_rows:
        combo_key = (row["scope"], row["algorithm"], row["geometry"])
        grouped[(row["scope"], row["method"])].append(row)
        if row["method"] == "RAW":
            raw_lookup[combo_key] = row

    combo_groups = defaultdict(list)
    for row in metric_rows:
        combo_groups[(row["scope"], row["algorithm"], row["geometry"])].append(row)
    for combo_key, rows in combo_groups.items():
        best_lookup[combo_key] = pick_best_method(rows)["method"]

    summary_rows = []
    for (scope, method), rows in sorted(grouped.items()):
        mae_vals = []
        rmse_vals = []
        p95_vals = []
        std_vals = []
        mae_improve = []
        rmse_improve = []
        p95_improve = []
        std_improve = []
        improved_mae_count = 0
        improved_rmse_count = 0
        best_win_count = 0

        for row in rows:
            combo_key = (row["scope"], row["algorithm"], row["geometry"])
            raw_row = raw_lookup[combo_key]

            mae_vals.append(float(row["mae_deg"]))
            rmse_vals.append(float(row["rmse_deg"]))
            p95_vals.append(float(row["p95_abs_error_deg"]))
            std_vals.append(float(row["std_signed_error_deg"]))

            mae_delta = float(raw_row["mae_deg"]) - float(row["mae_deg"])
            rmse_delta = float(raw_row["rmse_deg"]) - float(row["rmse_deg"])
            p95_delta = float(raw_row["p95_abs_error_deg"]) - float(row["p95_abs_error_deg"])
            std_delta = float(raw_row["std_signed_error_deg"]) - float(row["std_signed_error_deg"])
            mae_improve.append(mae_delta)
            rmse_improve.append(rmse_delta)
            p95_improve.append(p95_delta)
            std_improve.append(std_delta)
            if mae_delta > 1e-12:
                improved_mae_count += 1
            if rmse_delta > 1e-12:
                improved_rmse_count += 1
            if best_lookup[combo_key] == method:
                best_win_count += 1

        summary_rows.append(
            {
                "scope": scope,
                "method": method,
                "combo_count": len(rows),
                "avg_mae_deg": float(np.mean(mae_vals)),
                "avg_rmse_deg": float(np.mean(rmse_vals)),
                "avg_p95_abs_error_deg": float(np.mean(p95_vals)),
                "avg_std_signed_error_deg": float(np.mean(std_vals)),
                "avg_mae_improvement_deg_vs_raw": float(np.mean(mae_improve)),
                "avg_rmse_improvement_deg_vs_raw": float(np.mean(rmse_improve)),
                "avg_p95_improvement_deg_vs_raw": float(np.mean(p95_improve)),
                "avg_std_improvement_deg_vs_raw": float(np.mean(std_improve)),
                "combos_improved_mae": improved_mae_count,
                "combos_improved_rmse": improved_rmse_count,
                "mae_best_win_count": best_win_count,
            }
        )

    return summary_rows


def build_group_summary_rows(best_rows, group_key):
    grouped = defaultdict(list)
    for row in best_rows:
        grouped[(row["scope"], row[group_key])].append(row)

    summary_rows = []
    for (scope, group_value), rows in sorted(grouped.items()):
        best_method_counter = Counter(r["best_method"] for r in rows)
        summary_rows.append(
            {
                "scope": scope,
                group_key: group_value,
                "combo_count": len(rows),
                "avg_best_mae_improvement_deg": float(np.mean([r["mae_improvement_deg"] for r in rows])),
                "avg_best_mae_improvement_pct": float(np.mean([r["mae_improvement_pct"] for r in rows])),
                "avg_best_rmse_improvement_deg": float(np.mean([r["rmse_improvement_deg"] for r in rows])),
                "avg_best_rmse_improvement_pct": float(np.mean([r["rmse_improvement_pct"] for r in rows])),
                "avg_best_p95_improvement_deg": float(np.mean([r["p95_improvement_deg"] for r in rows])),
                "avg_best_std_improvement_deg": float(np.mean([r["std_improvement_deg"] for r in rows])),
                "most_common_best_method": best_method_counter.most_common(1)[0][0],
            }
        )
    return summary_rows


def plot_method_summary(summary_rows, out_path):
    combined_rows = [r for r in summary_rows if r["scope"] == "combined"]
    combined_rows.sort(key=lambda r: METHODS.index(r["method"]))
    labels = [METHOD_SHORT_LABELS[r["method"]] for r in combined_rows]
    mae_improve = [r["avg_mae_improvement_deg_vs_raw"] for r in combined_rows]
    rmse_improve = [r["avg_rmse_improvement_deg_vs_raw"] for r in combined_rows]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.bar(x - width / 2, mae_improve, width=width, label="Average MAE Reduction")
    ax.bar(x + width / 2, rmse_improve, width=width, label="Average RMSE Reduction")
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Improvement (deg)")
    ax.set_title("Average Post-Filter Improvement Across 18 Algorithm/Geometry Pairs")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_best_improvement_heatmap(best_rows, out_path):
    combined_rows = [r for r in best_rows if r["scope"] == "combined"]
    improvement = np.zeros((len(ALGORITHMS), len(GEOMETRIES)), dtype=float)
    labels = [["" for _ in range(len(GEOMETRIES))] for _ in range(len(ALGORITHMS))]

    for row in combined_rows:
        i = ALGORITHMS.index(row["algorithm"])
        j = list(GEOMETRIES.keys()).index(row["geometry"])
        improvement[i, j] = float(row["mae_improvement_pct"])
        labels[i][j] = METHOD_SHORT_LABELS[row["best_method"]]

    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    im = ax.imshow(improvement, cmap="viridis")
    ax.set_xticks(np.arange(len(GEOMETRIES)))
    ax.set_yticks(np.arange(len(ALGORITHMS)))
    ax.set_xticklabels(list(GEOMETRIES.keys()))
    ax.set_yticklabels(ALGORITHMS)
    ax.set_title("Best MAE Improvement by Algorithm and Geometry")

    for i in range(len(ALGORITHMS)):
        for j in range(len(GEOMETRIES)):
            ax.text(
                j,
                i,
                f"{improvement[i, j]:.1f}%\n{labels[i][j]}",
                ha="center",
                va="center",
                color="white" if improvement[i, j] > 18.0 else "black",
                fontsize=9,
            )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Best MAE Reduction vs Raw (%)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def write_summary_report(
    out_path,
    session_dirs,
    best_rows,
    method_summary_rows,
    geometry_summary_rows,
    algorithm_summary_rows,
):
    combined_best_rows = [r for r in best_rows if r["scope"] == "combined"]
    combined_method_rows = [r for r in method_summary_rows if r["scope"] == "combined"]
    combined_geom_rows = [r for r in geometry_summary_rows if r["scope"] == "combined"]
    combined_alg_rows = [r for r in algorithm_summary_rows if r["scope"] == "combined"]

    top_combo_rows = sorted(
        combined_best_rows,
        key=lambda r: (
            -float(r["mae_improvement_deg"]),
            -float(r["rmse_improvement_deg"]),
            r["algorithm"],
            r["geometry"],
        ),
    )[:5]
    top_method_rows = sorted(
        combined_method_rows,
        key=lambda r: (
            -float(r["avg_mae_improvement_deg_vs_raw"]),
            -float(r["avg_rmse_improvement_deg_vs_raw"]),
            METHODS.index(r["method"]),
        ),
    )
    top_geom_rows = sorted(combined_geom_rows, key=lambda r: -float(r["avg_best_mae_improvement_deg"]))
    top_alg_rows = sorted(combined_alg_rows, key=lambda r: -float(r["avg_best_mae_improvement_deg"]))

    lines = [
        "Post-Filter DOA Experiment Summary",
        "==================================",
        "",
        "Data",
        f"- Sessions: {', '.join(p.name for p in session_dirs)}",
        "- Source angles: 36 angles from -180 deg to +170 deg in 10 deg steps.",
        "- Captures: 30 captures per angle per session.",
        "",
        "Methods",
        "- RAW: original estimator output.",
        "- BIAS_ONLY: subtract a circular mean error learned from the training folds.",
        "- HARMONIC3: third-order circular harmonic calibration learned from the training folds.",
        "- MEDIAN5: causal circular median over the last 5 captures within each static-angle burst.",
        "- MEDIAN5_HARMONIC3: causal MEDIAN5 followed by HARMONIC3 calibration.",
        "",
        "Validation",
        "- Calibration methods use 6-fold leave-angle-subset-out cross-validation.",
        "- Angles are interleaved across folds so each fold contains unseen ground-truth angles.",
        "- MEDIAN5 uses only current and past captures and resets when the benchmark changes to a new static angle.",
        "",
        "Combined-scope headline results",
    ]

    for row in top_method_rows:
        lines.append(
            f"- {row['method']}: average MAE change {row['avg_mae_improvement_deg_vs_raw']:+.2f} deg, "
            f"average RMSE change {row['avg_rmse_improvement_deg_vs_raw']:+.2f} deg, "
            f"MAE best on {row['mae_best_win_count']} of {row['combo_count']} combos."
        )

    lines.extend(["", "Largest per-combo MAE improvements"])
    for row in top_combo_rows:
        lines.append(
            f"- {row['algorithm']} on {row['geometry']}: best method {row['best_method']}, "
            f"MAE {row['raw_mae_deg']:.2f} -> {row['best_mae_deg']:.2f} deg "
            f"({row['mae_improvement_deg']:.2f} deg, {row['mae_improvement_pct']:.1f}%), "
            f"RMSE {row['raw_rmse_deg']:.2f} -> {row['best_rmse_deg']:.2f} deg."
        )

    lines.extend(["", "Average best improvement by geometry"])
    for row in top_geom_rows:
        lines.append(
            f"- {row['geometry']}: average best MAE improvement {row['avg_best_mae_improvement_deg']:.2f} deg "
            f"({row['avg_best_mae_improvement_pct']:.1f}%), "
            f"average best RMSE improvement {row['avg_best_rmse_improvement_deg']:.2f} deg, "
            f"most common winning method {row['most_common_best_method']}."
        )

    lines.extend(["", "Average best improvement by algorithm"])
    for row in top_alg_rows:
        lines.append(
            f"- {row['algorithm']}: average best MAE improvement {row['avg_best_mae_improvement_deg']:.2f} deg "
            f"({row['avg_best_mae_improvement_pct']:.1f}%), "
            f"average best RMSE improvement {row['avg_best_rmse_improvement_deg']:.2f} deg, "
            f"most common winning method {row['most_common_best_method']}."
        )

    lines.extend(
        [
            "",
            "Interpretation",
            "- MEDIAN5 is strongest when the raw estimator already has low bias but noticeable frame-to-frame jitter.",
            "- HARMONIC3 is strongest when the raw estimator has a stable angular bias or warping trend.",
            "- MEDIAN5_HARMONIC3 is the most versatile hybrid because it first removes burst noise and then corrects residual bias.",
            "- The MEDIAN5 family assumes a quasi-static source over the 5-capture window, so its gains are most valid for the static-angle benchmark and slow-moving sources.",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv):
    session_dirs = resolve_session_dirs(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = load_estimate_rows(session_dirs)
    scope_map = {
        "combined": list(all_rows),
    }
    for session_dir in session_dirs:
        scope_map[session_dir.name] = [r for r in all_rows if r["session"] == session_dir.name]

    all_metric_rows = []
    combined_prediction_rows = []

    for scope_name, scope_rows in scope_map.items():
        metric_rows, prediction_rows, _ = collect_scope_metrics(scope_name, scope_rows)
        all_metric_rows.extend(metric_rows)
        combined_prediction_rows.extend(prediction_rows)

    all_metric_rows = sort_metric_rows(all_metric_rows)
    best_rows = build_best_by_combo_rows(all_metric_rows)
    method_summary_rows = build_method_summary_rows(all_metric_rows)
    geometry_summary_rows = build_group_summary_rows(best_rows, "geometry")
    algorithm_summary_rows = build_group_summary_rows(best_rows, "algorithm")

    write_csv(
        OUTPUT_DIR / "postfilter_metrics_by_combo.csv",
        list(all_metric_rows[0].keys()),
        all_metric_rows,
    )
    write_csv(
        OUTPUT_DIR / "postfilter_best_by_combo.csv",
        list(best_rows[0].keys()),
        best_rows,
    )
    write_csv(
        OUTPUT_DIR / "postfilter_method_summary.csv",
        list(method_summary_rows[0].keys()),
        method_summary_rows,
    )
    write_csv(
        OUTPUT_DIR / "postfilter_geometry_summary.csv",
        list(geometry_summary_rows[0].keys()),
        geometry_summary_rows,
    )
    write_csv(
        OUTPUT_DIR / "postfilter_algorithm_summary.csv",
        list(algorithm_summary_rows[0].keys()),
        algorithm_summary_rows,
    )
    if combined_prediction_rows:
        write_csv(
            OUTPUT_DIR / "postfilter_predictions_combined.csv",
            list(combined_prediction_rows[0].keys()),
            combined_prediction_rows,
        )

    plot_method_summary(method_summary_rows, OUTPUT_DIR / "postfilter_method_summary_combined.png")
    plot_best_improvement_heatmap(best_rows, OUTPUT_DIR / "postfilter_best_mae_improvement_heatmap_combined.png")
    write_summary_report(
        OUTPUT_DIR / "summary_report.txt",
        session_dirs,
        best_rows,
        method_summary_rows,
        geometry_summary_rows,
        algorithm_summary_rows,
    )

    print(f"Wrote post-filter experiment outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main(sys.argv[1:])
