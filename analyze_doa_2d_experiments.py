import csv
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from doa_2d_core import ALGORITHMS, DOA2DEstimator, GEOMETRIES, wrap_deg


ANALYSIS_DIR = Path("doa_2d_analysis")


def read_csv_rows(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_rows(rows):
    errs = np.array([float(r["signed_error_deg"]) for r in rows], dtype=np.float64)
    abs_errs = np.abs(errs)
    compute = np.array([float(r["compute_ms"]) for r in rows], dtype=np.float64)
    return {
        "count": int(len(rows)),
        "mean_signed_error_deg": float(np.mean(errs)),
        "std_signed_error_deg": float(np.std(errs)),
        "mae_deg": float(np.mean(abs_errs)),
        "mse_deg2": float(np.mean(np.square(errs))),
        "rmse_deg": float(np.sqrt(np.mean(np.square(errs)))),
        "mean_compute_ms": float(np.mean(compute)),
    }


def plot_lines(angle_rows, series_key, metric_key, xlabel, ylabel, title, out_path):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    series_values = sorted({r[series_key] for r in angle_rows})
    for series in series_values:
        rows = [r for r in angle_rows if r[series_key] == series]
        rows.sort(key=lambda r: float(r["ground_truth_deg"]))
        x = [float(r["ground_truth_deg"]) for r in rows]
        y = [float(r[metric_key]) for r in rows]
        ax.plot(x, y, marker="o", label=series)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_compute_time(pair_rows, out_path):
    pair_rows = sorted(pair_rows, key=lambda r: (r["geometry"], r["algorithm"]))
    labels = [f"{r['geometry']}\n{r['algorithm']}" for r in pair_rows]
    values = [float(r["mean_compute_ms"]) for r in pair_rows]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(np.arange(len(values)), values)
    ax.set_xticks(np.arange(len(values)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Mean Compute Time (ms)")
    ax.set_title("Average Compute Time by Geometry and Algorithm")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def sort_summary_rows(rows):
    return sorted(
        rows,
        key=lambda r: (
            float(r["mae_deg"]),
            float(r["rmse_deg"]),
            float(r["std_signed_error_deg"]),
            float(r["mean_compute_ms"]),
            r["algorithm"],
            r["geometry"],
        ),
    )


def build_rank_rows(pair_rows):
    geometry_rank_rows = []
    algorithm_rank_rows = []

    for geometry in GEOMETRIES:
        rows = sort_summary_rows([r for r in pair_rows if r["geometry"] == geometry])
        for rank, row in enumerate(rows, start=1):
            ranked = dict(row)
            ranked["rank_within_geometry"] = rank
            geometry_rank_rows.append(ranked)

    for algorithm in ALGORITHMS:
        rows = sort_summary_rows([r for r in pair_rows if r["algorithm"] == algorithm])
        for rank, row in enumerate(rows, start=1):
            ranked = dict(row)
            ranked["rank_within_algorithm"] = rank
            algorithm_rank_rows.append(ranked)

    return geometry_rank_rows, algorithm_rank_rows


def format_summary_line(row, rank_label):
    return (
        f"  {rank_label} {row['algorithm']} on {row['geometry']}: "
        f"MAE={float(row['mae_deg']):.2f} deg, "
        f"MSE={float(row['mse_deg2']):.2f} deg^2, "
        f"RMSE={float(row['rmse_deg']):.2f} deg, "
        f"STD={float(row['std_signed_error_deg']):.2f} deg, "
        f"mean compute={float(row['mean_compute_ms']):.2f} ms"
    )


def write_comparison_matrices(session_dir, pair_rows):
    row_lookup = {(row["algorithm"], row["geometry"]): row for row in pair_rows}
    metric_specs = [
        ("mae_deg", "mae_deg"),
        ("mse_deg2", "mse_deg2"),
        ("rmse_deg", "rmse_deg"),
        ("std_signed_error_deg", "std_signed_error_deg"),
        ("mean_compute_ms", "mean_compute_ms"),
    ]

    algorithm_matrix_rows = []
    for algorithm in ALGORITHMS:
        row = {"algorithm": algorithm}
        for geometry in GEOMETRIES:
            src = row_lookup[(algorithm, geometry)]
            for metric_key, metric_label in metric_specs:
                row[f"{geometry.lower()}_{metric_label}"] = src[metric_key]
        algorithm_matrix_rows.append(row)

    geometry_matrix_rows = []
    for geometry in GEOMETRIES:
        row = {"geometry": geometry}
        for algorithm in ALGORITHMS:
            src = row_lookup[(algorithm, geometry)]
            for metric_key, metric_label in metric_specs:
                row[f"{algorithm.lower()}_{metric_label}"] = src[metric_key]
        geometry_matrix_rows.append(row)

    algorithm_matrix_path = session_dir / "algorithm_comparison_matrix.csv"
    write_csv(algorithm_matrix_path, list(algorithm_matrix_rows[0].keys()), algorithm_matrix_rows)

    geometry_matrix_path = session_dir / "geometry_comparison_matrix.csv"
    write_csv(geometry_matrix_path, list(geometry_matrix_rows[0].keys()), geometry_matrix_rows)

    return algorithm_matrix_path, geometry_matrix_path


def write_text_report(session_dir, pair_rows, geometry_rank_rows, algorithm_rank_rows):
    lines = [
        f"Session: {session_dir}",
        "Ranking metric: lower MAE is better; MSE/RMSE/STD/compute shown for context.",
        "",
        "Best algorithm by geometry",
    ]

    for geometry in GEOMETRIES:
        rows = [r for r in geometry_rank_rows if r["geometry"] == geometry]
        if not rows:
            continue
        best = rows[0]
        lines.append(
            f"- {geometry}: {best['algorithm']} "
            f"(MAE={float(best['mae_deg']):.2f} deg, "
            f"MSE={float(best['mse_deg2']):.2f} deg^2, "
            f"RMSE={float(best['rmse_deg']):.2f} deg, "
            f"STD={float(best['std_signed_error_deg']):.2f} deg, "
            f"mean compute={float(best['mean_compute_ms']):.2f} ms)"
        )

    lines.extend(["", "Algorithm ranking within each geometry"])
    for geometry in GEOMETRIES:
        lines.append(f"{geometry}:")
        rows = [r for r in geometry_rank_rows if r["geometry"] == geometry]
        for row in rows:
            lines.append(format_summary_line(row, f"#{row['rank_within_geometry']}"))

    lines.extend(["", "Geometry ranking within each algorithm"])
    for algorithm in ALGORITHMS:
        lines.append(f"{algorithm}:")
        rows = [r for r in algorithm_rank_rows if r["algorithm"] == algorithm]
        for row in rows:
            lines.append(format_summary_line(row, f"#{row['rank_within_algorithm']}"))

    report_path = session_dir / "summary_report.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def resolve_session_dirs(argv):
    if argv:
        session_dirs = [Path(x) for x in argv]
    else:
        session_dirs = [p for p in sorted(ANALYSIS_DIR.iterdir()) if p.is_dir()] if ANALYSIS_DIR.exists() else []
    session_dirs = [p for p in session_dirs if (p / "raw_manifest.csv").exists()]
    if not session_dirs:
        raise FileNotFoundError("No raw-first session folders found.")
    return session_dirs


def compute_estimates(session_dir):
    manifest_path = session_dir / "raw_manifest.csv"
    manifest_rows = read_csv_rows(manifest_path)
    estimators = {
        (algorithm, geometry): DOA2DEstimator(algorithm, geometry=geometry)
        for algorithm in ALGORITHMS
        for geometry in GEOMETRIES
    }

    estimate_rows = []
    for manifest_row in manifest_rows:
        take_path = session_dir / manifest_row["raw_take_path"]
        data = np.load(take_path)
        frame = data["x"]

        for geometry in GEOMETRIES:
            for algorithm in ALGORITHMS:
                estimator = estimators[(algorithm, geometry)]
                compute_start = time.perf_counter()
                X = estimator.prepare_input(frame)
                estimated_deg = float(estimator.estimate(X))
                compute_ms = 1000.0 * (time.perf_counter() - compute_start)
                ground_truth_deg = float(wrap_deg(float(manifest_row["ground_truth_deg"])))
                signed_error_deg = float(wrap_deg(estimated_deg - ground_truth_deg))
                abs_error_deg = abs(signed_error_deg)

                estimate_rows.append(
                    {
                        "session_id": manifest_row["session_id"],
                        "take_id": int(manifest_row["take_id"]),
                        "ground_truth_deg": ground_truth_deg,
                        "sample_idx": int(manifest_row["sample_idx"]),
                        "algorithm": algorithm,
                        "geometry": geometry,
                        "selected_mics": ",".join(str(i) for i in estimator.selected_indices),
                        "estimated_deg": estimated_deg,
                        "signed_error_deg": signed_error_deg,
                        "abs_error_deg": abs_error_deg,
                        "compute_ms": compute_ms,
                        "block_size": int(manifest_row["block_size"]),
                        "sample_rate_hz": float(manifest_row["sample_rate_hz"]),
                        "raw_take_path": manifest_row["raw_take_path"],
                    }
                )
    return estimate_rows


def build_summaries(estimate_rows):
    pair_rows = []
    per_angle_rows = []

    for geometry in GEOMETRIES:
        for algorithm in ALGORITHMS:
            pair_group = [r for r in estimate_rows if r["algorithm"] == algorithm and r["geometry"] == geometry]
            stats = summarize_rows(pair_group)
            row = {"algorithm": algorithm, "geometry": geometry}
            row.update(stats)
            pair_rows.append(row)

            angle_values = sorted({float(r["ground_truth_deg"]) for r in pair_group})
            for angle in angle_values:
                angle_group = [r for r in pair_group if float(r["ground_truth_deg"]) == angle]
                angle_stats = summarize_rows(angle_group)
                angle_row = {
                    "algorithm": algorithm,
                    "geometry": geometry,
                    "ground_truth_deg": angle,
                }
                angle_row.update(angle_stats)
                per_angle_rows.append(angle_row)

    return pair_rows, per_angle_rows


def analyze_session(session_dir):
    print(f"\nAnalyzing session: {session_dir}")
    estimate_rows = compute_estimates(session_dir)
    if not estimate_rows:
        print("No raw takes found in session.")
        return

    estimates_path = session_dir / "estimates.csv"
    write_csv(estimates_path, list(estimate_rows[0].keys()), estimate_rows)

    pair_rows, per_angle_rows = build_summaries(estimate_rows)
    write_csv(session_dir / "pair_summary.csv", list(pair_rows[0].keys()), pair_rows)
    write_csv(session_dir / "geometry_summary.csv", list(pair_rows[0].keys()), pair_rows)
    write_csv(session_dir / "per_angle_summary.csv", list(per_angle_rows[0].keys()), per_angle_rows)
    geometry_rank_rows, algorithm_rank_rows = build_rank_rows(pair_rows)
    write_csv(
        session_dir / "algorithm_ranking_by_geometry.csv",
        list(geometry_rank_rows[0].keys()),
        geometry_rank_rows,
    )
    write_csv(
        session_dir / "geometry_ranking_by_algorithm.csv",
        list(algorithm_rank_rows[0].keys()),
        algorithm_rank_rows,
    )
    algorithm_matrix_path, geometry_matrix_path = write_comparison_matrices(session_dir, pair_rows)
    report_path = write_text_report(session_dir, pair_rows, geometry_rank_rows, algorithm_rank_rows)

    legacy_paths = [
        session_dir / "overall_summary.csv",
        session_dir / "line3_mae_vs_angle.png",
        session_dir / "line3_rmse_vs_angle.png",
        session_dir / "line3_std_vs_angle.png",
    ]
    for legacy_path in legacy_paths:
        if legacy_path.exists():
            legacy_path.unlink()

    for geometry in GEOMETRIES:
        geometry_rows = [r for r in per_angle_rows if r["geometry"] == geometry]
        plot_lines(
            geometry_rows,
            series_key="algorithm",
            metric_key="mae_deg",
            xlabel="Ground-Truth Angle (deg)",
            ylabel="MAE (deg)",
            title=f"{geometry} MAE vs Angle",
            out_path=session_dir / f"{geometry.lower()}_mae_vs_angle.png",
        )
        plot_lines(
            geometry_rows,
            series_key="algorithm",
            metric_key="rmse_deg",
            xlabel="Ground-Truth Angle (deg)",
            ylabel="RMSE (deg)",
            title=f"{geometry} RMSE vs Angle",
            out_path=session_dir / f"{geometry.lower()}_rmse_vs_angle.png",
        )
        plot_lines(
            geometry_rows,
            series_key="algorithm",
            metric_key="std_signed_error_deg",
            xlabel="Ground-Truth Angle (deg)",
            ylabel="Signed Error Std (deg)",
            title=f"{geometry} Error Std vs Angle",
            out_path=session_dir / f"{geometry.lower()}_std_vs_angle.png",
        )

    for algorithm in ALGORITHMS:
        algorithm_rows = [r for r in per_angle_rows if r["algorithm"] == algorithm]
        plot_lines(
            algorithm_rows,
            series_key="geometry",
            metric_key="mae_deg",
            xlabel="Ground-Truth Angle (deg)",
            ylabel="MAE (deg)",
            title=f"{algorithm} MAE vs Angle by Geometry",
            out_path=session_dir / f"{algorithm.lower()}_geometry_mae_vs_angle.png",
        )

    plot_compute_time(pair_rows, session_dir / "compute_time_by_pair.png")

    print("Best algorithm by geometry (ranked by MAE):")
    for geometry in GEOMETRIES:
        rows = [row for row in geometry_rank_rows if row["geometry"] == geometry]
        if not rows:
            continue
        best = rows[0]
        print(
            f"  {geometry}: {best['algorithm']} "
            f"(MAE={float(best['mae_deg']):.2f} deg, "
            f"MSE={float(best['mse_deg2']):.2f} deg^2, "
            f"RMSE={float(best['rmse_deg']):.2f} deg, "
            f"STD={float(best['std_signed_error_deg']):.2f} deg, "
            f"mean compute={float(best['mean_compute_ms']):.2f} ms)"
        )

    print("Algorithm ranking within each geometry:")
    for geometry in GEOMETRIES:
        print(f"  {geometry}:")
        geometry_rows = [row for row in geometry_rank_rows if row["geometry"] == geometry]
        for row in geometry_rows:
            print(
                f"    #{row['rank_within_geometry']} {row['algorithm']}: "
                f"MAE={row['mae_deg']:.2f} deg, MSE={row['mse_deg2']:.2f} deg^2, "
                f"RMSE={row['rmse_deg']:.2f} deg, "
                f"STD={row['std_signed_error_deg']:.2f} deg, mean compute={row['mean_compute_ms']:.2f} ms"
            )
    print("Geometry ranking within each algorithm:")
    for algorithm in ALGORITHMS:
        print(f"  {algorithm}:")
        algorithm_rows = [row for row in algorithm_rank_rows if row["algorithm"] == algorithm]
        for row in algorithm_rows:
            print(
                f"    #{row['rank_within_algorithm']} {row['geometry']}: "
                f"MAE={row['mae_deg']:.2f} deg, MSE={row['mse_deg2']:.2f} deg^2, "
                f"RMSE={row['rmse_deg']:.2f} deg, "
                f"STD={row['std_signed_error_deg']:.2f} deg, mean compute={row['mean_compute_ms']:.2f} ms"
            )
    print(f"Saved algorithm comparison matrix to {algorithm_matrix_path}")
    print(f"Saved geometry comparison matrix to {geometry_matrix_path}")
    print(f"Saved ranking report to {report_path}")
    print(f"Saved derived outputs to {session_dir}")


def main(argv):
    session_dirs = resolve_session_dirs(argv)
    for session_dir in session_dirs:
        analyze_session(session_dir)


if __name__ == "__main__":
    main(sys.argv[1:])
