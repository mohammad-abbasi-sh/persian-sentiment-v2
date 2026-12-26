"""Classification metrics, computed plainly (no sklearn needed)."""

from __future__ import annotations

from .data import LABELS


def evaluate(y_true: list[str], y_pred: list[str]) -> dict:
    """Accuracy, per-label precision/recall/F1, and a confusion matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("cannot evaluate an empty prediction list")

    confusion = {t: {p: 0 for p in LABELS} for t in LABELS}
    correct = 0
    for true, pred in zip(y_true, y_pred):
        confusion[true][pred] += 1
        correct += true == pred

    per_label = {}
    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in LABELS if other != label)
        fn = sum(confusion[label][other] for other in LABELS if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_label[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }

    macro_f1 = sum(m["f1"] for m in per_label.values()) / len(LABELS)
    return {
        "accuracy": round(correct / len(y_true), 4),
        "macro_f1": round(macro_f1, 4),
        "per_label": per_label,
        "confusion": confusion,
        "n": len(y_true),
    }


def format_report(metrics: dict) -> str:
    """Human-readable report, stable enough to paste into a README."""
    lines = [
        f"accuracy   {metrics['accuracy']:.4f}  (n={metrics['n']})",
        f"macro F1   {metrics['macro_f1']:.4f}",
        "",
        f"{'label':<10} {'precision':>9} {'recall':>7} {'f1':>7} {'support':>8}",
    ]
    for label in LABELS:
        m = metrics["per_label"][label]
        lines.append(
            f"{label:<10} {m['precision']:>9.4f} {m['recall']:>7.4f} "
            f"{m['f1']:>7.4f} {m['support']:>8}"
        )
    lines += ["", "confusion (rows = true, cols = predicted):"]
    lines.append(f"{'':<10}" + "".join(f"{label:>10}" for label in LABELS))
    for true in LABELS:
        row = metrics["confusion"][true]
        lines.append(f"{true:<10}" + "".join(f"{row[p]:>10}" for p in LABELS))
    return "\n".join(lines)
