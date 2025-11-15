import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def load_scores(artifacts_dir: Path) -> List[Tuple[str, str, float, float]]:
    """Return a list of (paper_number, title, mean_score, std_score) tuples."""
    score_map: DefaultDict[str, dict] = defaultdict(
        lambda: {"title": "", "scores": []}
    )

    for csv_path in artifacts_dir.glob("*_ai_likelihood_scores*.csv"):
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

    averaged_scores: List[Tuple[str, str, float, float]] = []
    for paper_number, data in score_map.items():
        scores = data["scores"]
        if scores:
            mean_score = float(np.mean(scores))
            std_score = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
            averaged_scores.append(
                (paper_number, data["title"], mean_score, std_score)
            )

    averaged_scores.sort(key=lambda item: item[2], reverse=True)
    return averaged_scores


def plot_scores(
    averages: List[Tuple[str, str, float, float]],
    output_path: Path,
) -> None:
    """Plot the averaged scores in descending order and save to disk."""
    if not averages:
        raise SystemExit("No scores found in artifacts directory.")

    y_values = np.array([score for _, _, score, _ in averages])
    std_values = np.array([std for _, _, _, std in averages])
    x_values = np.arange(len(y_values))

    plt.figure(figsize=(12, 6))
    plt.plot(x_values, y_values, color="#1f77b4", linewidth=2)

    if np.any(std_values > 0):
        upper = y_values + std_values
        lower = y_values - std_values
        plt.fill_between(
            x_values,
            lower,
            upper,
            color="#1f77b4",
            alpha=0.2,
            label="±1 std dev",
        )

    plt.title("Average AI-Likelihood Scores (Higher = More Likely AI)")
    plt.xlabel("Papers (sorted by average score)")
    plt.ylabel("Average score")
    plt.grid(True, linestyle="--", alpha=0.3)
    if np.any(std_values > 0):
        plt.legend(loc="upper right")
    plt.gca().set_xlim(0, len(x_values) - 1)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collate AI-likelihood score CSVs and plot descending curve."
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts",
        help="Directory containing *_ai_likelihood_scores*.csv files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts" / "ai_likelihood_curve.png",
        help="Destination path for the generated plot.",
    )
    args = parser.parse_args()

    averages = load_scores(args.artifacts_dir)
    plot_scores(averages, args.output)
    print(f"Processed {len(averages)} papers. Plot saved to {args.output}")


if __name__ == "__main__":
    main()
