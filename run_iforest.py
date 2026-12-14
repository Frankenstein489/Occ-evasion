
import argparse
import os

import numpy as np
import pandas as pd

from src.blackbox import random_noise_evade, random_search_evade
from src.data import load_flows_csv, make_splits, synthetic_flows
from src.fgsm import controllable_mask
from src.iforest import if_scores, train_iforest
from src.metrics import evaluate, threshold_at_fpr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--label-col", default="Label")
    p.add_argument("--benign-label", default="BENIGN")
    p.add_argument("--max-rows", type=int, default=50_000, help="rows per class")
    p.add_argument("--controllable", nargs="*", default=None,
                   help="substrings of attacker-controllable feature names (default: all)")
    p.add_argument("--target-fpr", type=float, default=0.01)
    p.add_argument("--eps", nargs="*", type=float, default=[0.0, 0.25, 0.5, 1.0, 2.0])
    p.add_argument("--n-queries", type=int, default=50)
    p.add_argument("--n-estimators", type=int, default=200)
    p.add_argument("--epochs", type=int, default=30, help="autoencoder epochs (transfer)")
    p.add_argument("--steps", type=int, default=20, help="PGD steps (transfer)")
    p.add_argument("--skip-transfer", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)

    if args.synthetic:
        print("WARNING: synthetic placeholder data. Do not report these numbers.")
        X, y, names = synthetic_flows(seed=args.seed)
    else:
        if not args.csv:
            p.error("provide --csv or --synthetic")
        X, y, names = load_flows_csv(args.csv, args.label_col, args.benign_label,
                                     args.max_rows, args.seed)

    d = make_splits(X, y, args.seed)
    mask = (np.ones(len(names), dtype=np.float32) if args.controllable is None
            else controllable_mask(names, args.controllable))
    print(f"{int(mask.sum())}/{len(names)} features perturbable:",
          [n for n, m in zip(names, mask) if m])
    if mask.sum() == 0:
        raise SystemExit("No features matched --controllable; check column names.")

    forest = train_iforest(d["train"], args.n_estimators, args.seed)
    score = lambda A: if_scores(forest, A)
    thr = threshold_at_fpr(score(d["val"]), args.target_fpr)
    benign_scores = score(d["test_benign"])
    atk, lo, hi = d["test_attack"], d["lo"], d["hi"]

    rows = []

    def record(name, eps, adv):
        res = evaluate(benign_scores, score(adv), thr)
        rows.append({"model": "iforest", "attack": name, "eps": eps, **res})
        print(f"{name:<9} eps={eps:<5} recall={res['recall']:.3f}  "
              f"FPR={res['fpr']:.3f}  AUROC={res['auroc']:.3f}")

    ae = None
    ae_scores = None
    if not args.skip_transfer:
        import torch
        from src.autoencoder import anomaly_scores, train_autoencoder
        from src.pgd import pgd_evade
        torch.manual_seed(args.seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ae = train_autoencoder(d["train"], d["val"], epochs=args.epochs,
                               seed=args.seed, device=device, verbose=False)
        ae_thr = threshold_at_fpr(anomaly_scores(ae, d["val"], device), args.target_fpr)
        ae_benign = anomaly_scores(ae, d["test_benign"], device)

    for eps in args.eps:
        if eps == 0:
            record("none", eps, atk)
            continue
        record("random", eps, random_noise_evade(atk, eps, mask, lo, hi, rng))
        record("search", eps, random_search_evade(score, atk, eps, mask, lo, hi,
                                                  args.n_queries, rng))
        if ae is not None:
            adv = pgd_evade(ae, atk, eps, mask, lo, hi, steps=args.steps, device=device)
            record("transfer", eps, adv)
            res = evaluate(ae_benign, anomaly_scores(ae, adv, device), ae_thr)
            rows.append({"model": "autoencoder", "attack": "pgd_source", "eps": eps, **res})
            print(f"  (autoencoder on its own PGD samples: recall={res['recall']:.3f})")

    os.makedirs("results", exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    out_path = f"results/if{tag}_seed{args.seed}.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print("saved", out_path)


if __name__ == "__main__":
    main()
