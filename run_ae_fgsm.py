
import argparse
import os

import numpy as np
import pandas as pd
import torch

from src.autoencoder import anomaly_scores, train_autoencoder
from src.data import load_flows_csv, make_splits, synthetic_flows
from src.fgsm import controllable_mask, fgsm_evade
from src.pgd import pgd_evade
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
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--eps", nargs="*", type=float, default=[0.0, 0.1, 0.25, 0.5, 1.0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--attack", choices=["fgsm", "pgd"], default="fgsm")
    p.add_argument("--steps", type=int, default=20, help="PGD steps")
    p.add_argument("--tag", default="", help="label added to the results filename")
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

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

    model = train_autoencoder(d["train"], d["val"], epochs=args.epochs,
                              seed=args.seed, device=device)
    thr = threshold_at_fpr(anomaly_scores(model, d["val"], device), args.target_fpr)
    benign_scores = anomaly_scores(model, d["test_benign"], device)

    rows = []
    for eps in args.eps:
        if eps == 0:
            adv = d["test_attack"]
        elif args.attack == "pgd":
            adv = pgd_evade(model, d["test_attack"], eps, mask, d["lo"], d["hi"],
                            steps=args.steps, device=device)
        else:
            adv = fgsm_evade(model, d["test_attack"], eps, mask, d["lo"], d["hi"], device)
        res = evaluate(benign_scores, anomaly_scores(model, adv, device), thr)
        rows.append({"model": "autoencoder", "attack": args.attack.upper(), "eps": eps, **res})
        print(f"eps={eps:<5} recall={res['recall']:.3f}  "
              f"FPR={res['fpr']:.3f}  AUROC={res['auroc']:.3f}")

    os.makedirs("results", exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    out_path = f"results/ae_{args.attack}{tag}_seed{args.seed}.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print("saved", out_path)


if __name__ == "__main__":
    main()
