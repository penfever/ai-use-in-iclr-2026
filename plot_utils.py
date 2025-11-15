from typing import List, Tuple

import numpy as np


def compute_trend_line(review_scores: np.ndarray, ai_scores: np.ndarray):
    """Return (coeffs, x_fit, y_fit, r2) for a linear fit."""
    coeffs = np.polyfit(review_scores, ai_scores, deg=1)
    x_fit = np.linspace(review_scores.min(), review_scores.max(), 200)
    y_fit = np.polyval(coeffs, x_fit)

    residuals = ai_scores - np.polyval(coeffs, review_scores)
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((ai_scores - np.mean(ai_scores)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0

    return coeffs, x_fit, y_fit, float(r2)
