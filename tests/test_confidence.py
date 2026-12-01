"""Tests for confidence interval and statistical analysis."""

import pytest

from tracelens.analyzer.confidence import (
    ConfidenceInterval,
    ParetoPoint,
    VariantStats,
    bootstrap_ci,
    compute_pareto_frontier,
    generate_recommendation,
    is_significantly_different,
    wilson_score_interval,
)


def test_wilson_score_basic():
    """Test Wilson score interval for typical case."""
    ci = wilson_score_interval(80, 100, confidence=0.95)

    assert ci.point_estimate == 0.80
    assert ci.lower < 0.80
    assert ci.upper > 0.80
    assert ci.lower > 0.70  # Reasonable lower bound
    assert ci.upper < 0.90  # Reasonable upper bound
    assert ci.method == "wilson"


def test_wilson_score_edge_cases():
    """Test Wilson score with extreme proportions."""
    # 100% success
    ci_all = wilson_score_interval(100, 100)
    assert ci_all.point_estimate == 1.0
    assert ci_all.upper > 0.99  # Very close to 1.0 (capped by min)
    assert ci_all.lower < 1.0  # Should have uncertainty

    # 0% success
    ci_none = wilson_score_interval(0, 100)
    assert ci_none.point_estimate == 0.0
    assert ci_none.lower < 0.01  # Very close to 0.0 (capped by max)
    assert ci_none.upper > 0.0  # Should have uncertainty

    # Zero trials
    ci_zero = wilson_score_interval(0, 0)
    assert ci_zero.lower == 0.0
    assert ci_zero.upper == 1.0


def test_wilson_score_small_sample():
    """Test Wilson score with small sample."""
    ci = wilson_score_interval(2, 5)

    assert ci.point_estimate == 0.4
    # Small sample should have wider interval
    assert ci.width > 0.3


def test_bootstrap_ci_basic():
    """Test bootstrap CI for mean."""
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    ci = bootstrap_ci(values, seed=42)

    assert 4.0 < ci.point_estimate < 6.0
    assert ci.lower < ci.point_estimate
    assert ci.upper > ci.point_estimate
    assert ci.method == "bootstrap"


def test_bootstrap_ci_reproducible():
    """Bootstrap with same seed should give same result."""
    values = [1, 2, 3, 4, 5]
    ci1 = bootstrap_ci(values, seed=123)
    ci2 = bootstrap_ci(values, seed=123)

    assert ci1.lower == ci2.lower
    assert ci1.upper == ci2.upper


def test_bootstrap_ci_empty():
    """Bootstrap with empty values."""
    ci = bootstrap_ci([])

    assert ci.lower == 0.0
    assert ci.upper == 0.0
    assert ci.point_estimate == 0.0


def test_bootstrap_ci_custom_statistic():
    """Bootstrap with custom statistic (median)."""
    def median(x):
        s = sorted(x)
        n = len(s)
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2

    values = [1, 2, 3, 4, 100]  # Outlier-heavy
    ci = bootstrap_ci(values, statistic=median, seed=42)

    # Median should be robust to outlier
    assert ci.point_estimate == 3.0


def test_confidence_interval_contains():
    ci = ConfidenceInterval(lower=0.3, upper=0.7, point_estimate=0.5)

    assert ci.contains(0.5)
    assert ci.contains(0.3)
    assert ci.contains(0.7)
    assert not ci.contains(0.2)
    assert not ci.contains(0.8)


def test_confidence_interval_overlaps():
    ci1 = ConfidenceInterval(lower=0.3, upper=0.6, point_estimate=0.45)
    ci2 = ConfidenceInterval(lower=0.5, upper=0.8, point_estimate=0.65)
    ci3 = ConfidenceInterval(lower=0.7, upper=0.9, point_estimate=0.8)

    assert ci1.overlaps(ci2)  # Overlap at 0.5-0.6
    assert ci2.overlaps(ci3)  # Overlap at 0.7-0.8
    assert not ci1.overlaps(ci3)  # No overlap


def test_is_significantly_different():
    ci_high = ConfidenceInterval(lower=0.7, upper=0.9, point_estimate=0.8)
    ci_low = ConfidenceInterval(lower=0.3, upper=0.5, point_estimate=0.4)
    ci_mid = ConfidenceInterval(lower=0.5, upper=0.7, point_estimate=0.6)

    assert is_significantly_different(ci_high, ci_low)
    assert not is_significantly_different(ci_high, ci_mid)  # Overlapping


def test_pareto_frontier_basic():
    points = [
        ("A", 0.9, 0.10),  # High success, high cost - Pareto optimal
        ("B", 0.8, 0.05),  # Med success, low cost - Pareto optimal
        ("C", 0.7, 0.08),  # Dominated by B
        ("D", 0.6, 0.10),  # Dominated by A and B
    ]

    result = compute_pareto_frontier(points)
    result_dict = {p.name: p for p in result}

    assert result_dict["A"].is_pareto_optimal
    assert result_dict["B"].is_pareto_optimal
    assert not result_dict["C"].is_pareto_optimal
    assert not result_dict["D"].is_pareto_optimal
    assert "B" in result_dict["C"].dominated_by


def test_pareto_frontier_all_optimal():
    """All points on the frontier."""
    points = [
        ("A", 0.9, 0.10),
        ("B", 0.7, 0.05),
        ("C", 0.5, 0.02),
    ]

    result = compute_pareto_frontier(points)

    assert all(p.is_pareto_optimal for p in result)


def test_generate_recommendation_single():
    stats = VariantStats(
        name="only_one",
        n_trials=100,
        n_successes=80,
        success_rate=0.8,
        success_rate_ci=wilson_score_interval(80, 100),
        total_cost=1.0,
        cost_per_trial=0.01,
        cost_per_success=0.0125,
        cost_ci=bootstrap_ci([0.01] * 100, seed=42),
        latency_p50=100,
        latency_p95=200,
        latency_ci=bootstrap_ci([100] * 100, seed=42),
    )

    rec = generate_recommendation([stats])

    assert "only_one" in rec
    assert "80" in rec or "0.8" in rec


def test_generate_recommendation_comparison():
    stats_good = VariantStats(
        name="good",
        n_trials=100,
        n_successes=90,
        success_rate=0.9,
        success_rate_ci=wilson_score_interval(90, 100),
        total_cost=2.0,
        cost_per_trial=0.02,
        cost_per_success=0.022,
        cost_ci=bootstrap_ci([0.02] * 100, seed=42),
        latency_p50=100,
        latency_p95=200,
        latency_ci=bootstrap_ci([100] * 100, seed=42),
    )

    stats_cheap = VariantStats(
        name="cheap",
        n_trials=100,
        n_successes=70,
        success_rate=0.7,
        success_rate_ci=wilson_score_interval(70, 100),
        total_cost=0.5,
        cost_per_trial=0.005,
        cost_per_success=0.007,
        cost_ci=bootstrap_ci([0.005] * 100, seed=42),
        latency_p50=50,
        latency_p95=100,
        latency_ci=bootstrap_ci([50] * 100, seed=42),
    )

    rec = generate_recommendation([stats_good, stats_cheap])

    # Should mention significant difference
    assert "significantly" in rec.lower() or "no statistically" in rec.lower()
    # Should mention cost tradeoff
    assert "cost" in rec.lower()


def test_generate_recommendation_mock_warning():
    stats = VariantStats(
        name="mock_test",
        n_trials=10,
        n_successes=5,
        success_rate=0.5,
        success_rate_ci=wilson_score_interval(5, 10),
        total_cost=0.1,
        cost_per_trial=0.01,
        cost_per_success=0.02,
        cost_ci=bootstrap_ci([0.01] * 10, seed=42),
        latency_p50=100,
        latency_p95=200,
        latency_ci=bootstrap_ci([100] * 10, seed=42),
        is_mock=True,
    )

    rec = generate_recommendation([stats])

    assert "mock" in rec.lower()
