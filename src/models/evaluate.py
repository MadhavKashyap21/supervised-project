"""
Model Evaluation: Computes classification metrics, confusion matrices,
ROC-AUC, and feature importance rankings.
"""
import json
from typing import Dict, Any, List
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def evaluate_model_performance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray = None,
    feature_names: List[str] = None,
    model: Any = None
) -> Dict[str, Any]:
    """
    Computes a comprehensive suite of evaluation metrics for the supervised matching model.
    """
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    roc_auc = 0.0
    if y_prob is not None:
        try:
            if y_prob.ndim == 2:
                prob_pos = y_prob[:, 1]
            else:
                prob_pos = y_prob
            roc_auc = float(roc_auc_score(y_true, prob_pos))
        except Exception:
            roc_auc = 0.0

    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    # Extract feature importances if model provides them
    importances = {}
    if model is not None and feature_names:
        if hasattr(model, "feature_importances_"):
            raw_imp = model.feature_importances_
            importances = {name: float(imp) for name, imp in zip(feature_names, raw_imp)}
            importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "classification_report": report,
        "feature_importances": importances
    }
