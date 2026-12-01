"""Judge calibration: measure agreement between LLM judge and human labels.

Provides:
- Agreement rate (simple accuracy)
- Cohen's kappa (chance-corrected agreement)
- Confusion matrix
- Per-class metrics
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CalibrationResult:
    """Result of judge calibration against human labels."""

    n_samples: int
    agreement_rate: float  # Simple accuracy
    cohens_kappa: float  # Chance-corrected agreement
    confusion_matrix: dict[str, dict[str, int]]  # actual -> predicted -> count
    per_class_metrics: dict[str, dict[str, float]]  # class -> {precision, recall, f1}

    def summary(self) -> str:
        """Human-readable summary of calibration results."""
        lines = [
            "=" * 50,
            "Judge Calibration Report",
            "=" * 50,
            "",
            f"Samples evaluated: {self.n_samples}",
            f"Agreement rate: {self.agreement_rate:.1%}",
            f"Cohen's kappa: {self.cohens_kappa:.3f}",
            "",
            "Kappa interpretation:",
            "  < 0.20: Poor agreement",
            "  0.20-0.40: Fair agreement",
            "  0.40-0.60: Moderate agreement",
            "  0.60-0.80: Substantial agreement",
            "  > 0.80: Almost perfect agreement",
            "",
            f"Your kappa ({self.cohens_kappa:.3f}): {_interpret_kappa(self.cohens_kappa)}",
            "",
        ]

        if self.per_class_metrics:
            lines.append("Per-class metrics:")
            for cls, metrics in self.per_class_metrics.items():
                lines.append(
                    f"  {cls}: precision={metrics['precision']:.2f}, "
                    f"recall={metrics['recall']:.2f}, f1={metrics['f1']:.2f}"
                )

        lines.append("")
        lines.append("=" * 50)

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "n_samples": self.n_samples,
            "agreement_rate": self.agreement_rate,
            "cohens_kappa": self.cohens_kappa,
            "kappa_interpretation": _interpret_kappa(self.cohens_kappa),
            "confusion_matrix": self.confusion_matrix,
            "per_class_metrics": self.per_class_metrics,
        }


def _interpret_kappa(kappa: float) -> str:
    """Interpret Cohen's kappa value."""
    if kappa < 0:
        return "Less than chance agreement"
    elif kappa < 0.20:
        return "Poor agreement"
    elif kappa < 0.40:
        return "Fair agreement"
    elif kappa < 0.60:
        return "Moderate agreement"
    elif kappa < 0.80:
        return "Substantial agreement"
    else:
        return "Almost perfect agreement"


def compute_cohens_kappa(
    actual: list[str],
    predicted: list[str],
) -> float:
    """Compute Cohen's kappa coefficient.

    Cohen's kappa measures inter-rater agreement for categorical items,
    accounting for agreement occurring by chance.

    kappa = (p_o - p_e) / (1 - p_e)

    where:
    - p_o = observed agreement (accuracy)
    - p_e = expected agreement by chance

    Args:
        actual: List of actual/human labels
        predicted: List of predicted/judge labels

    Returns:
        Cohen's kappa coefficient (-1 to 1, typically 0 to 1)
    """
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have same length")

    n = len(actual)
    if n == 0:
        return 0.0

    # Get all unique labels
    labels = sorted(set(actual) | set(predicted))

    # Build confusion matrix counts
    matrix: dict[str, dict[str, int]] = {a: {p: 0 for p in labels} for a in labels}
    for a, p in zip(actual, predicted):
        matrix[a][p] += 1

    # Observed agreement (accuracy)
    agreements = sum(matrix[label][label] for label in labels)
    p_o = agreements / n

    # Expected agreement by chance
    # p_e = sum over labels of (p(actual=label) * p(predicted=label))
    p_e = 0.0
    for label in labels:
        # Proportion of actual with this label
        actual_count = sum(matrix[label].values())
        p_actual = actual_count / n

        # Proportion of predicted with this label
        pred_count = sum(matrix[a][label] for a in labels)
        p_pred = pred_count / n

        p_e += p_actual * p_pred

    # Avoid division by zero
    if p_e >= 1.0:
        return 1.0 if p_o >= 1.0 else 0.0

    kappa = (p_o - p_e) / (1 - p_e)
    return kappa


def compute_confusion_matrix(
    actual: list[str],
    predicted: list[str],
) -> dict[str, dict[str, int]]:
    """Compute confusion matrix.

    Args:
        actual: List of actual labels
        predicted: List of predicted labels

    Returns:
        Nested dict: matrix[actual][predicted] = count
    """
    labels = sorted(set(actual) | set(predicted))
    matrix: dict[str, dict[str, int]] = {a: {p: 0 for p in labels} for a in labels}

    for a, p in zip(actual, predicted):
        matrix[a][p] += 1

    return matrix


def compute_per_class_metrics(
    actual: list[str],
    predicted: list[str],
) -> dict[str, dict[str, float]]:
    """Compute precision, recall, F1 for each class.

    Args:
        actual: List of actual labels
        predicted: List of predicted labels

    Returns:
        Dict mapping class -> {precision, recall, f1}
    """
    labels = sorted(set(actual) | set(predicted))
    metrics: dict[str, dict[str, float]] = {}

    for label in labels:
        # True positives: predicted label and actual is label
        tp = sum(1 for a, p in zip(actual, predicted) if p == label and a == label)

        # False positives: predicted label but actual is not label
        fp = sum(1 for a, p in zip(actual, predicted) if p == label and a != label)

        # False negatives: actual is label but predicted is not
        fn = sum(1 for a, p in zip(actual, predicted) if a == label and p != label)

        # Precision = tp / (tp + fp)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        # Recall = tp / (tp + fn)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        # F1 = 2 * precision * recall / (precision + recall)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    return metrics


def calibrate_judge(
    human_labels: list[str],
    judge_labels: list[str],
) -> CalibrationResult:
    """Calibrate judge against human labels.

    Args:
        human_labels: List of human-assigned labels (e.g., ["pass", "fail", ...])
        judge_labels: List of judge-assigned labels for the same items

    Returns:
        CalibrationResult with agreement metrics
    """
    if len(human_labels) != len(judge_labels):
        raise ValueError(
            f"Label lists must have same length: "
            f"human={len(human_labels)}, judge={len(judge_labels)}"
        )

    n = len(human_labels)
    if n == 0:
        return CalibrationResult(
            n_samples=0,
            agreement_rate=0.0,
            cohens_kappa=0.0,
            confusion_matrix={},
            per_class_metrics={},
        )

    # Simple agreement rate
    agreements = sum(1 for h, j in zip(human_labels, judge_labels) if h == j)
    agreement_rate = agreements / n

    # Cohen's kappa
    kappa = compute_cohens_kappa(human_labels, judge_labels)

    # Confusion matrix
    confusion = compute_confusion_matrix(human_labels, judge_labels)

    # Per-class metrics
    per_class = compute_per_class_metrics(human_labels, judge_labels)

    return CalibrationResult(
        n_samples=n,
        agreement_rate=agreement_rate,
        cohens_kappa=kappa,
        confusion_matrix=confusion,
        per_class_metrics=per_class,
    )


def calibrate_from_file(
    labels_path: str,
    separator: str = ",",
) -> CalibrationResult:
    """Load labels from a CSV file and calibrate.

    Expected format:
    item_id,human_label,judge_label
    1,pass,pass
    2,fail,pass
    ...

    Args:
        labels_path: Path to CSV file
        separator: Column separator

    Returns:
        CalibrationResult
    """
    human_labels = []
    judge_labels = []

    with open(labels_path, "r", encoding="utf-8") as f:
        # Skip header
        f.readline()

        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split(separator)
            if len(parts) >= 3:
                human_labels.append(parts[1].strip())
                judge_labels.append(parts[2].strip())

    return calibrate_judge(human_labels, judge_labels)
