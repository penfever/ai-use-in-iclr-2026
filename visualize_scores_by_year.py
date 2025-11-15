import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


PERCENTILE_GRID = np.linspace(0.0, 1.0, 500)
SCORE_MAX = 10.0  # Expected maximum score on 1-10 scale
BASE_YEAR_PATTERN = re.compile(r"2023")


def load_scores_from_directory(dir_path: Path) -> np.ndarray:
    """Aggregate per-paper average scores from all CSVs in a directory."""
    score_map: DefaultDict[str, Dict[str, List[float]]] = defaultdict(
        lambda: {"title": "", "scores": []}
    )

    csv_files = sorted(dir_path.glob("*_ai_likelihood_scores*.csv"))
    if not csv_files:
        return np.array([])

    for csv_path in csv_files:
        with csv_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                paper_number = row.get("paper_number")
                if not paper_number:
                    continue
                title = row.get("title") or score_map[paper_number]["title"]
                score_value = row.get("score")
                try:
                    score = float(score_value) if score_value not in ("", None) else None
                except (TypeError, ValueError):
                    score = None

                if score is None:
                    continue

                score_map[paper_number]["title"] = title
                score_map[paper_number]["scores"].append(score)

    means: List[float] = []
    for data in score_map.values():
        scores = data["scores"]
        if scores:
            means.append(float(np.mean(scores)))

    if not means:
        return np.array([])

    # Sort in descending order (most AI-likely first)
    return np.sort(np.array(means))[::-1]


def compute_curve(scores: np.ndarray) -> np.ndarray:
    """Return interpolated curve values on a fixed percentile grid."""
    if scores.size == 0:
        return np.zeros_like(PERCENTILE_GRID)

    percentiles = np.linspace(0.0, 1.0, scores.size, endpoint=True)
    return np.interp(PERCENTILE_GRID, percentiles, scores)


def compute_auc_percentage(y_values: np.ndarray) -> float:
    """Area under the curve as percentage of the full plot area (score range)."""
    raw_auc = float(np.trapezoid(y_values, PERCENTILE_GRID))
    max_area = SCORE_MAX * (PERCENTILE_GRID[-1] - PERCENTILE_GRID[0])
    if max_area == 0:
        return 0.0
    return 100.0 * raw_auc / max_area


def compute_ci(scores: np.ndarray) -> float:
    """Return 95% confidence interval (half-width) for mean of scores."""
    if scores.size <= 1:
        return 0.0
    std = float(np.std(scores, ddof=1))
    return 1.96 * std / np.sqrt(scores.size)


def discover_artifact_directories(root: Path) -> Dict[str, Path]:
    """Find artifact directories of the form artifacts_* mapped by label."""
    mapping: Dict[str, Path] = {}
    for path in root.iterdir():
        if path.is_dir() and path.name.startswith("artifacts_"):
            label = path.name.replace("artifacts_", "", 1)
            mapping[label] = path
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare AI likelihood curves across artifact directories (one per year). "
            "Generates a static PNG with shaded AUC differences."
        )
    )
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing artifacts_* subdirectories (default: script directory).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts" / "ai_likelihood_curve_by_year.png",
        help="Output path for the generated PNG.",
    )
    args = parser.parse_args()

    directories = discover_artifact_directories(args.root_dir)
    if not directories:
        raise SystemExit(f"No artifacts_* directories found under {args.root_dir}")

    # Identify base directory (first matching 2023)
    base_label = None
    for label in sorted(directories):
        if BASE_YEAR_PATTERN.search(label):
            base_label = label
            break
    if base_label is None:
        raise SystemExit("No base directory containing '2023' found among artifacts_* directories.")

    # Load scores per year
    year_scores: Dict[str, np.ndarray] = {}
    for label, path in directories.items():
        scores = load_scores_from_directory(path)
        if scores.size == 0:
            print(f"Warning: No valid scores found in {path}")
            continue
        year_scores[label] = scores

    if base_label not in year_scores:
        raise SystemExit(f"Base directory '{base_label}' has no valid scores; cannot compare.")

    # Prepare curves and stats
    curves: Dict[str, np.ndarray] = {}
    auc_values: Dict[str, float] = {}
    ci_values: Dict[str, float] = {}

    for label, scores in year_scores.items():
        curve = compute_curve(scores)
        curves[label] = curve
        auc_values[label] = compute_auc_percentage(curve)
        ci_values[label] = compute_ci(scores)

    base_curve = curves[base_label]
    base_auc_pct = auc_values[base_label]

    # Plot
    plt.figure(figsize=(12, 7))
    colors = plt.cm.viridis(np.linspace(0, 1, len(curves)))

    for idx, (label, curve) in enumerate(sorted(curves.items())):
        color = colors[idx]
        auc = auc_values[label]
        auc_pct = auc
        if label == base_label:
            legend_text = f"{label} (AUC {auc_pct:.1f}%, 95% CI ±{ci_values[label]:.2f})"
        else:
            delta_pct = auc_pct - base_auc_pct
            legend_text = (
                f"{label} (AUC {auc_pct:.1f}%, Δ {delta_pct:+.1f}%, 95% CI ±{ci_values[label]:.2f})"
            )

        plt.plot(
            PERCENTILE_GRID,
            curve,
            label=legend_text,
            color=color,
            linewidth=2,
        )
        # Shade overall area under each curve
        plt.fill_between(
            PERCENTILE_GRID,
            np.zeros_like(curve),
            curve,
            color=color,
            alpha=0.10,
        )

    # Shade positive delta relative to base (for other years)
    for idx, (label, curve) in enumerate(sorted(curves.items())):
        if label == base_label:
            continue
        color = colors[idx]
        diff = np.maximum(curve - base_curve, 0.0)
        if np.any(diff > 0):
            plt.fill_between(
                PERCENTILE_GRID,
                base_curve,
                base_curve + diff,
                where=diff > 0,
                color=color,
                alpha=0.25,
            )

    plt.title("AI Likelihood Curves by Year")
    plt.xlabel("Percentile (0 = most likely AI-generated)")
    plt.ylabel("Average AI likelihood score")
    plt.legend(loc="upper right", fontsize=9)
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=200)
    print(f"Saved comparison plot to {args.output}")


if __name__ == "__main__":
    main()
