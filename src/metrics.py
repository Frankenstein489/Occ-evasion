"""Detection metrics at a threshold fixed on benign validation data. NumPy only."""
import numpy as np
from sklearn.metrics import roc_auc_score


def threshold_at_fpr(benign_val_scores, target_fpr=0.01):
    """Score threshold so that ~target_fpr of benign validation samples are flagged."""
    return float(np.quantile(benign_val_scores, 1.0 - target_fpr))


def evaluate(benign_scores, attack_scores, threshold):
    """Recall on attacks, FPR on benign test, and AUROC (score = anomaly score)."""
    recall = float((attack_scores > threshold).mean())
    fpr = float((benign_scores > threshold).mean())
    y = np.concatenate([np.zeros(len(benign_scores)), np.ones(len(attack_scores))])
    auroc = float(roc_auc_score(y, np.concatenate([benign_scores, attack_scores])))
    return {"recall": recall, "fpr": fpr, "auroc": auroc}
