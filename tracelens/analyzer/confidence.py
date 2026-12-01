"""Statistical confidence intervals and hypothesis testing.

Provides:
- Wilson score interval for binomial proportions (success rates)
- Bootstrap confidence intervals for other metrics
- Statistical significance testing
- Pareto ranking for multi-objective optimization

All calculations use stdlib only (no numpy/scipy dependency).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Optional

# Z-scores for common confidence levels
Z_SCORES = {
    0.90: 1.645,
    0.95: 1.960,
    0.99: 2.576,
}


@dataclass(frozen=True)
class ConfidenceInterval:
    """A confidence interval with lower and upper bounds."""

    lower: float
    upper: float
    point_estimate: float
    confidence_level: float = 0.95
    method: str = "unknown"

    @property
    def width(self) -> float:
        return self.upper - self.lower

    @property
    def margin_of_error(self) -> float:
        return self.width / 2

    def contains(self, value: float) -> bool:
        """Check if a value falls within this interval."""
        return self.lower <= value <= self.upper

    def overlaps(self, other: "ConfidenceInterval") -> bool:
        """Check if two intervals overlap (suggesting no significant difference)."""
        return self.lower <= other.upper and other.lower <= self.upper


def wilson_score_interval(
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Wilson score interval for binomial proportion.

    This is the recommended method for success rate confidence intervals,
    especially with small samples or extreme proportions (near 0 or 1).

    Args:
        successes: Number of successes
        trials: Total number of trials
        confidence: Confidence level (0.90, 0.95, or 0.99)

    Returns:
        ConfidenceInterval with lower and upper bounds
    """
    if trials == 0:
        return ConfidenceInterval(
            lower=0.0,
            upper=1.0,
            point_estimate=0.5,
            confidence_level=confidence,
            method="wilson",
        )

    z = Z_SCORES.get(confidence, 1.96)
    p = successes / trials
    n = trials

    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denominator

    return ConfidenceInterval(
        lower=max(0.0, center - margin),
        upper=min(1.0, center + margin),
        point_estimate=p,
        confidence_level=confidence,
        method="wilson",
    )


def bootstrap_ci(
    values: list[float],
    statistic: Callable[[list[float]], float] = lambda x: sum(x) / len(x) if x else 0,
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: Optional[int] = None,
) -> ConfidenceInterval:
    """Bootstrap confidence interval for any statistic.

    Uses percentile bootstrap method (simple and robust).

    Args:
        values: List of observed values
        statistic: Function to compute the statistic (default: mean)
        confidence: Confidence level
        n_bootstrap: Number of bootstrap samples
        seed: Random seed for reproducibility

    Returns:
        ConfidenceInterval with lower and upper bounds
    """
    if not values:
        return ConfidenceInterval(
            lower=0.0,
            upper=0.0,
            point_estimate=0.0,
            confidence_level=confidence,
            method="bootstrap",
        )

    if seed is not None:
        random.seed(seed)

    n = len(values)
    point_estimate = statistic(values)

    # Generate bootstrap samples
    bootstrap_stats = []
    for _ in range(n_bootstrap):
        sample = [random.choice(values) for _ in range(n)]
        bootstrap_stats.append(statistic(sample))

    # Sort and find percentiles
    bootstrap_stats.sort()
    alpha = 1 - confidence
    lower_idx = int(alpha / 2 * n_bootstrap)
    upper_idx = int((1 - alpha / 2) * n_bootstrap) - 1

    return ConfidenceInterval(
        lower=bootstrap_stats[lower_idx],
        upper=bootstrap_stats[upper_idx],
        point_estimate=point_estimate,
        confidence_level=confidence,
        method="bootstrap",
    )


def is_significantly_different(
    ci1: ConfidenceInterval,
    ci2: ConfidenceInterval,
) -> bool:
    """Test if two metrics are significantly different.

    Uses the overlap method: if confidence intervals don't overlap,
    the difference is statistically significant.

    This is a conservative test - non-overlap guarantees significance,
    but overlap doesn't guarantee non-significance.
    """
    return not ci1.overlaps(ci2)


def effect_size(mean1: float, mean2: float, pooled_std: float) -> float:
    """Calculate Cohen's d effect size.

    Args:
        mean1: Mean of first group
        mean2: Mean of second group
        pooled_std: Pooled standard deviation

    Returns:
        Cohen's d effect size
    """
    if pooled_std == 0:
        return 0.0 if mean1 == mean2 else float("inf")
    return (mean1 - mean2) / pooled_std


@dataclass(frozen=True)
class VariantStats:
    """Statistics for a single variant with confidence intervals."""

    name: str
    n_trials: int
    n_successes: int
    success_rate: float
    success_rate_ci: ConfidenceInterval
    total_cost: float
    cost_per_trial: float
    cost_per_success: float
    cost_ci: ConfidenceInterval
    latency_p50: float
    latency_p95: float
    latency_ci: ConfidenceInterval
    is_mock: bool = False


@dataclass(frozen=True)
class ParetoPoint:
    """A point in the Pareto frontier analysis."""

    name: str
    success_rate: float
    cost_per_success: float
    is_pareto_optimal: bool
    dominated_by: list[str]


def compute_pareto_frontier(
    points: list[tuple[str, float, float]],  # (name, success_rate, cost_per_success)
) -> list[ParetoPoint]:
    """Compute Pareto frontier for success rate vs cost tradeoff.

    A point is Pareto optimal if no other point has both:
    - Higher success rate AND lower cost per success

    Args:
        points: List of (name, success_rate, cost_per_success) tuples

    Returns:
        List of ParetoPoint objects with optimality flags
    """
    results = []

    for name, sr, cps in points:
        dominated_by = []

        for other_name, other_sr, other_cps in points:
            if other_name == name:
                continue
            # Other dominates this point if it's better in both dimensions
            if other_sr >= sr and other_cps <= cps:
                if other_sr > sr or other_cps < cps:  # Strictly better in at least one
                    dominated_by.append(other_name)

        results.append(
            ParetoPoint(
                name=name,
                success_rate=sr,
                cost_per_success=cps,
                is_pareto_optimal=len(dominated_by) == 0,
                dominated_by=dominated_by,
            )
        )

    return results


def generate_recommendation(
    variants: list[VariantStats],
    significance_level: float = 0.95,
) -> str:
    """Generate a plain-language recommendation based on statistical analysis.

    Only claims differences when confidence intervals support them.

    Args:
        variants: List of VariantStats to compare
        significance_level: Required confidence level for claims

    Returns:
        Human-readable recommendation string
    """
    if not variants:
        return "No variants to compare."

    if len(variants) == 1:
        v = variants[0]
        mock_note = " (mock data - run with real model for meaningful results)" if v.is_mock else ""
        return (
            f"Single variant '{v.name}': "
            f"{v.success_rate:.1%} success rate "
            f"(95% CI: {v.success_rate_ci.lower:.1%}-{v.success_rate_ci.upper:.1%}), "
            f"${v.cost_per_success:.4f}/success{mock_note}."
        )

    # Sort by success rate
    sorted_variants = sorted(variants, key=lambda v: v.success_rate, reverse=True)
    best = sorted_variants[0]
    second = sorted_variants[1] if len(sorted_variants) > 1 else None

    lines = []

    # Check if difference is significant
    if second and is_significantly_different(best.success_rate_ci, second.success_rate_ci):
        lines.append(
            f"'{best.name}' is significantly better than '{second.name}' "
            f"({best.success_rate:.1%} vs {second.success_rate:.1%}, non-overlapping 95% CIs)."
        )
    else:
        lines.append(
            f"No statistically significant difference between top variants "
            f"('{best.name}' at {best.success_rate:.1%}, "
            f"'{second.name}' at {second.success_rate:.1%} - CIs overlap)."
        )

    # Cost analysis
    cheapest = min(
        variants, key=lambda v: v.cost_per_success if v.cost_per_success > 0 else float("inf")
    )
    if cheapest.name != best.name:
        lines.append(
            f"However, '{cheapest.name}' has the lowest cost per success "
            f"(${cheapest.cost_per_success:.4f} vs ${best.cost_per_success:.4f})."
        )

    # Pareto analysis
    pareto_points = compute_pareto_frontier(
        [(v.name, v.success_rate, v.cost_per_success) for v in variants if v.cost_per_success > 0]
    )
    pareto_optimal = [p.name for p in pareto_points if p.is_pareto_optimal]

    if len(pareto_optimal) > 1:
        lines.append(f"Pareto-optimal variants (best tradeoff): {', '.join(pareto_optimal)}.")
    elif pareto_optimal:
        lines.append(f"'{pareto_optimal[0]}' is Pareto-optimal (best accuracy/cost tradeoff).")

    # Mock data warning
    if any(v.is_mock for v in variants):
        lines.append(
            "Note: Results include mock data. Run with real models for production decisions."
        )

    return " ".join(lines)
