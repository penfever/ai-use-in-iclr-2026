import argparse
import csv
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import openreview
import plotly.express as px
from plot_utils import compute_trend_line

DEFAULT_DELAY = 0.1


def load_ai_scores(artifacts_dir: Path) -> Dict[str, Tuple[str, float]]:
    """Aggregate AI likelihood scores across CSVs."""
    score_map: DefaultDict[str, dict] = defaultdict(
        lambda: {"title": "", "scores": []}
    )

    csv_files = sorted(artifacts_dir.glob("*_ai_likelihood_scores*.csv"))
    if not csv_files:
        raise SystemExit(
            f"No *_ai_likelihood_scores*.csv files found in {artifacts_dir}"
        )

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

    ai_scores: Dict[str, Tuple[str, float]] = {}
    for paper_number, data in score_map.items():
        scores = data["scores"]
        if scores:
            ai_scores[paper_number] = (
                data["title"],
                float(np.mean(scores)),
            )

    if not ai_scores:
        raise SystemExit("No AI scores available after aggregation.")

    return ai_scores


def parse_rating(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value)
    match = re.match(r"\s*(\d+(\.\d+)?)", text)
    if match:
        return float(match.group(1))
    return None


def fetch_review_scores(
    client: openreview.api.OpenReviewClient,
    paper_numbers: List[str],
    conference_prefix: str,
    delay: float,
) -> Dict[str, float]:
    score_map: Dict[str, float] = {}
    invitation_errors: List[str] = []
    missing_invitation: List[str] = []
    missing_ratings: List[str] = []
    total = len(paper_numbers)

    for index, paper_number in enumerate(paper_numbers, start=1):
        candidate_invitations = [
            f"{conference_prefix}/Paper{paper_number}/-/Official_Review",
            f"{conference_prefix}/Submission{paper_number}/-/Official_Review",
            f"{conference_prefix}/Paper{paper_number}/-/Review",
            f"{conference_prefix}/Submission{paper_number}/-/Review",
        ]

        notes: List[openreview.api.Note] = []

        for invitation in candidate_invitations:
            try:
                notes = client.get_notes(invitation=invitation)
            except Exception as exc:  # pylint: disable=broad-except
                invitation_errors.append(f"{paper_number} [{invitation}]: {exc}")
                continue

            if notes:
                break

        if not notes:
            missing_invitation.append(str(paper_number))
            notes = []

        ratings: List[float] = []
        for note in notes:
            rating_field = note.content.get("rating")
            if isinstance(rating_field, dict):
                rating_value = rating_field.get("value")
            else:
                rating_value = rating_field
            rating = parse_rating(rating_value)
            if rating is not None:
                ratings.append(rating)

        if ratings:
            score_map[paper_number] = float(np.mean(ratings))
        else:
            if not notes:
                missing_invitation.append(paper_number)
            else:
                missing_ratings.append(paper_number)

        progress = index / total
        bar_width = 40
        filled = int(bar_width * progress)
        bar = "#" * filled + "-" * (bar_width - filled)
        sys.stdout.write(
            f"\rFetching reviews: [{bar}] {index}/{total} papers ({progress:.0%})"
        )
        sys.stdout.flush()

        if delay:
            time.sleep(delay)

    sys.stdout.write("\n")

    if invitation_errors:
        unique_errors = invitation_errors[:10]
        sys.stderr.write(
            "Warning: Errors retrieving invitations:\n  " + "\n  ".join(unique_errors) + "\n"
        )
    if missing_invitation:
        unique_missing_invitation = sorted(set(missing_invitation))
        sample = ", ".join(unique_missing_invitation[:10])
        sys.stderr.write(
            f"Warning: No reviews found for {len(unique_missing_invitation)} papers "
            f"(first entries: {sample})\n"
        )
    if missing_ratings:
        unique_missing_ratings = sorted(set(missing_ratings))
        sample = ", ".join(unique_missing_ratings[:10])
        sys.stderr.write(
            f"Warning: Reviews without rating field for {len(unique_missing_ratings)} papers "
            f"(first entries: {sample})\n"
        )

    return score_map


def plot_scatter(
    combined: List[Tuple[str, str, float, float]],
    output_path: Path,
) -> None:
    if not combined:
        raise SystemExit("No overlapping papers with both AI scores and review ratings.")

    ai_scores = np.array([item[2] for item in combined])
    review_scores = np.array([item[3] for item in combined])

    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(
        review_scores,
        ai_scores,
        c=ai_scores,
        cmap="viridis",
        edgecolor="k",
        alpha=0.75,
    )

    r2_text = ""
    if len(review_scores) >= 2:
        _, x_fit, y_fit, r2 = compute_trend_line(review_scores, ai_scores)
        plt.plot(x_fit, y_fit, color="orange", linewidth=2, label="Trend line")
        r2_text = f"R² = {r2:.3f}"

    plt.colorbar(scatter, label="AI likelihood (avg)")
    plt.title("AI Likelihood vs Average Review Rating")
    plt.xlabel("Average review rating (higher = better)")
    plt.ylabel("Average AI likelihood score (higher = more likely AI)")
    if r2_text:
        plt.gca().text(
            0.05,
            0.95,
            r2_text,
            transform=plt.gca().transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )
    plt.gca().invert_xaxis()
    if len(review_scores) >= 2:
        plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)


def plot_scatter_interactive(
    combined: List[Tuple[str, str, float, float]],
    output_html: Path,
) -> None:
    if not combined:
        raise SystemExit("No overlapping papers with both AI scores and review ratings.")

    ai_scores = np.array([item[2] for item in combined])
    review_scores = np.array([item[3] for item in combined])
    titles = [item[1] for item in combined]
    paper_numbers = [item[0] for item in combined]

    fig = px.scatter(
        x=review_scores,
        y=ai_scores,
        color=ai_scores,
        color_continuous_scale="Viridis",
        hover_name=titles,
        hover_data={"Paper #": paper_numbers, "Review rating": review_scores, "AI score": ai_scores},
    )

    fig.update_traces(marker=dict(size=10, line=dict(width=1, color="black")), opacity=0.8)

    if len(review_scores) >= 2:
        coeffs, x_fit, y_fit, r2 = compute_trend_line(review_scores, ai_scores)
        fig.add_traces(
            px.line(x=x_fit, y=y_fit, labels={"x": "Average review rating", "y": "Average AI likelihood"}).data
        )
        fig.add_annotation(
            x=review_scores.max(),
            y=y_fit[np.argmax(x_fit)],
            text=f"R² = {r2:.3f}",
            showarrow=False,
            xanchor="right",
            bgcolor="rgba(255,255,255,0.7)",
        )

    fig.update_layout(
        title="AI Likelihood vs Average Review Rating (Interactive)",
        xaxis_title="Average review rating (higher = better)",
        yaxis_title="Average AI likelihood score (higher = more likely AI)",
        xaxis=dict(autorange="reversed"),
    )

    fig.write_html(output_html)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot AI-likelihood vs review ratings scatter plot."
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
        default=Path(__file__).resolve().parent
        / "artifacts"
        / "ai_vs_reviews_scatter.png",
        help="Destination path for the generated plot.",
    )
    parser.add_argument(
        "--output-html",
        type=Path,
        default=Path(__file__).resolve().parent
        / "artifacts"
        / "ai_vs_reviews_scatter.html",
        help="Destination path for the interactive HTML plot.",
    )
    parser.add_argument(
        "--conference-prefix",
        type=str,
        default="ICLR.cc/2026/Conference",
        help="Conference prefix for review invitations.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY,
        help="Courtesy delay between OpenReview requests (seconds).",
    )
    args = parser.parse_args()

    username = os.getenv("OPENREVIEW_USERNAME")
    password = os.getenv("OPENREVIEW_PASSWORD")
    if not username or not password:
        raise SystemExit(
            "OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD must be set in the environment."
        )

    ai_scores = load_ai_scores(args.artifacts_dir)
    client = openreview.api.OpenReviewClient(
        baseurl="https://api2.openreview.net",
        username=username,
        password=password,
    )

    review_scores = fetch_review_scores(
        client,
        list(ai_scores.keys()),
        args.conference_prefix,
        args.delay,
    )

    if not review_scores:
        raise SystemExit(
            "No review ratings retrieved. See warnings above for missing or malformed reviews."
        )

    combined: List[Tuple[str, str, float, float]] = []
    for paper_number, (title, ai_score) in ai_scores.items():
        review_score = review_scores.get(paper_number)
        if review_score is not None:
            combined.append((paper_number, title, ai_score, review_score))

    plot_scatter(combined, args.output)
    plot_scatter_interactive(combined, args.output_html)
    print(
        f"Processed {len(combined)} papers with both AI likelihood and review ratings. "
        f"Plots saved to {args.output} and {args.output_html}"
    )


if __name__ == "__main__":
    main()
