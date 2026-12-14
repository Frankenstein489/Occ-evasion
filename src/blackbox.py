
import numpy as np


def random_noise_evade(X, eps, mask, lo, hi, rng):
    """One random +/-eps jitter per sample (like the timing-jitter test in the DDoS repo).
    The attacker never queries the detector."""
    noise = rng.choice([-1.0, 1.0], size=X.shape).astype(np.float32) * eps * mask
    return np.clip(X + noise, lo, hi).astype(np.float32)


def random_search_evade(score_fn, X, eps, mask, lo, hi, n_queries=50, rng=None,
                        batch_size=2000):
    """Score-based black-box attack: for each sample try n_queries random +/-eps
    perturbations and keep the one the detector scores as LEAST anomalous.
    Needs query access to the anomaly score (n_queries queries per sample)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    out = np.empty_like(X)
    for i in range(0, len(X), batch_size):
        xb = X[i:i + batch_size]
        best_x, best_s = xb.copy(), score_fn(xb)
        for _ in range(n_queries):
            noise = rng.choice([-1.0, 1.0], size=xb.shape).astype(np.float32) * eps * mask
            cand = np.clip(xb + noise, lo, hi).astype(np.float32)
            s = score_fn(cand)
            better = s < best_s
            best_x[better] = cand[better]
            best_s = np.where(better, s, best_s)
        out[i:i + batch_size] = best_x
    return out
