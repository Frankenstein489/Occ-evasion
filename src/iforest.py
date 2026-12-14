import numpy as np
from sklearn.ensemble import IsolationForest


def train_iforest(X_train, n_estimators=200, seed=0):
    model = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
    return model.fit(X_train)


def if_scores(model, X):
    """Anomaly score: negated score_samples, so bigger means more anomalous."""
    return -model.score_samples(X)
