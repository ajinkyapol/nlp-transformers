"""Select thresholds on a group-disjoint calibration set, never on test data."""

from collections.abc import Sequence
from numbers import Integral

import numpy as np
from sklearn.metrics import f1_score, fbeta_score


def _validate_inputs(probabilities, targets, labels):
    """Return validated arrays and an ordered, nonempty vocabulary."""
    if not isinstance(labels, (list, tuple)) or not labels:
        raise ValueError("labels must be a nonempty sequence of unique strings")
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("labels must be nonempty strings")
    if len(set(labels)) != len(labels):
        raise ValueError("labels must be unique")
    try:
        probabilities = np.asarray(probabilities, dtype=float)
        targets = np.asarray(targets, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("probabilities and targets must be numeric arrays") from error
    if probabilities.ndim != 2 or targets.ndim != 2:
        raise ValueError("probabilities and targets must be two-dimensional")
    if probabilities.shape != targets.shape or probabilities.shape[1] != len(labels):
        raise ValueError("probabilities and targets must have shape (N, len(labels))")
    if probabilities.shape[0] == 0:
        raise ValueError("at least one row is required")
    if not np.isfinite(probabilities).all() or not np.isfinite(targets).all():
        raise ValueError("probabilities and targets must be finite")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("probabilities must be in [0, 1]")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("targets must be binary")
    return probabilities, targets.astype(np.int8), list(labels)


def calibrate(probabilities, targets, groups: Sequence[str], labels: list[str],
              task: str, min_groups: int = 20) -> dict:
    """Choose micro-F1 global and support-gated per-label thresholds.

    Predictions use probability >= threshold. Equal scores choose the lowest
    threshold in the ascending grid. A group is positive for a label if any of
    its rows is positive, and is negative only if all its rows are negative.
    F-scores with no positive actual or predicted labels are zero. The result
    contains only JSON-serializable values; pass ``thresholds`` to evaluate.
    """
    probabilities, targets, labels = _validate_inputs(probabilities, targets, labels)
    if task not in ("listing_type", "listing_status", "amenities"):
        raise ValueError("task must be listing_type, listing_status, or amenities")
    if isinstance(min_groups, bool) or not isinstance(min_groups, Integral) or min_groups < 1:
        raise ValueError("min_groups must be a positive integer")
    if isinstance(groups, (str, bytes)):
        raise ValueError("groups must contain one nonempty string per row")
    try:
        groups = list(groups)
    except TypeError as error:
        raise ValueError("groups must contain one nonempty string per row") from error
    if len(groups) != len(targets) or any(
        not isinstance(group, str) or not group.strip() for group in groups
    ):
        raise ValueError("groups must contain one nonempty string per row")

    grid = [step / 100 for step in range(30, 80)]
    # Binary flattening gives multilabel micro-F1, including for a single label.
    actual_flat = targets.ravel()
    global_scores = [
        float(f1_score(actual_flat, (probabilities >= threshold).ravel(), zero_division=0))
        for threshold in grid
    ]
    global_index = int(np.argmax(global_scores))
    global_threshold = grid[global_index]
    beta = 1.0 if task == "amenities" else 0.5

    group_indices = {group: index for index, group in enumerate(dict.fromkeys(groups))}
    grouped_targets = np.zeros((len(group_indices), len(labels)), dtype=np.int8)
    np.maximum.at(grouped_targets, [group_indices[group] for group in groups], targets)
    thresholds, supports, fallback_reasons = {}, {}, {}
    for column, label in enumerate(labels):
        positives = int(grouped_targets[:, column].sum())
        negatives = len(group_indices) - positives
        supports[label] = {
            "positive_groups": positives,
            "negative_groups": negatives,
            "positive_rows": int(targets[:, column].sum()),
            "negative_rows": int(len(targets) - targets[:, column].sum()),
        }
        missing = []
        if positives < min_groups:
            missing.append("positive_groups")
        if negatives < min_groups:
            missing.append("negative_groups")
        if missing:
            thresholds[label] = global_threshold
            fallback_reasons[label] = "insufficient " + " and ".join(missing)
            continue
        scores = [
            float(fbeta_score(targets[:, column], probabilities[:, column] >= threshold,
                              beta=beta, zero_division=0))
            for threshold in grid
        ]
        thresholds[label] = grid[int(np.argmax(scores))]
        fallback_reasons[label] = None

    return {
        "task": task,
        "labels": labels,
        "global_threshold": global_threshold,
        "thresholds": thresholds,
        "support": supports,
        "fallback_reasons": fallback_reasons,
        "objective": {"global": "micro_f1", "per_label": f"f{beta:g}"},
        "grid": grid,
        "min_groups": int(min_groups),
        "tie_break": "lowest_threshold",
        "comparison": ">=",
        "global_score": global_scores[global_index],
    }