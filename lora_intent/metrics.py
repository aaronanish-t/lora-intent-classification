"""Scores shared by every method, so the results table compares like with like."""

from __future__ import annotations


def score(y_true: list[int], y_pred: list[int | None], n_labels: int) -> dict[str, float]:
    """Accuracy, macro-F1 and the share of outputs that were not a valid intent.

    An invalid prediction (None) counts as wrong for every metric.
    """
    from sklearn.metrics import f1_score

    if len(y_true) != len(y_pred):
        raise ValueError(f"{len(y_true)} labels but {len(y_pred)} predictions")
    if not y_true:
        raise ValueError("nothing to score")
    invalid = sum(p is None for p in y_pred)
    filled = [p if p is not None else -1 for p in y_pred]  # -1 is never a true label
    correct = sum(t == p for t, p in zip(y_true, filled))
    return {
        "n": len(y_true),
        "accuracy": correct / len(y_true),
        "macro_f1": float(f1_score(y_true, filled, labels=list(range(n_labels)), average="macro", zero_division=0)),
        "invalid_rate": invalid / len(y_true),
    }
