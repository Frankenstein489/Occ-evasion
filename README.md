# Evasion Robustness of One-Class Detectors on CIC-IDS2017 DDoS Traffic

A small, reproducible study of how well one-class anomaly detectors (trained on
benign traffic only) hold up when an attacker deliberately perturbs attack flows
to look benign.

**Question.** How much does detection fall under evasion, and does it matter
which features the attacker is able to change?

**Short answer (preliminary, 3 seeds, one day of traffic).**

- A benign-only autoencoder detects 43.8% of DDoS flows at a 1% false-positive rate.
- A white-box PGD attacker that can change all 78 features cuts this to 15.4% (ε = 2).
- An attacker limited to 28 timing and packet-size features cuts it to 32.8%, a smaller
  effect with high variance across seeds.
- An Isolation Forest is a poor detector on this data from the start (4.7% recall),
  so its evasion results are not informative. Reported as a negative result.

This project follows an earlier synthetic-data prototype
(`Ddos-attack-bot-detector`). Results from that repo do not carry over to the real
traffic used here; see Limitations.

---

## Setup

| Item      | Value                                                                                          |
| --------- | ---------------------------------------------------------------------------------------------- |
| Dataset   | CIC-IDS2017 (MachineLearningCVE CSVs), file `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` |
| Classes   | `BENIGN` vs `DDoS`                                                                             |
| Sampling  | up to 50,000 rows per class (random, seeded); rows with NaN/inf dropped                        |
| Split     | benign: 60% train / 20% validation / 20% test; **all attack rows go to the test set**          |
| Features  | 78 numeric flow features, standardized (scaler fit on benign train only)                       |
| Threshold | set on benign validation scores so ~1% of benign flows are flagged (target FPR = 0.01)         |
| Seeds     | 0, 1, 2 (each seed changes the sample, the split and the model initialization)                 |
| Metric    | recall on attack flows at the fixed threshold (AUROC and FPR also logged)                      |

### Detectors

- **Autoencoder:** fully connected (78 → 64 → 32 → 8 → 32 → 64 → 78), trained on benign
  train data for 30 epochs (Adam, lr 1e-3, batch 256, best validation loss kept).
  Anomaly score = mean squared reconstruction error.
- **Isolation Forest:** 200 trees, trained on benign train data. Anomaly score =
  negated `score_samples`.

### Attacks (applied to attack flows only; benign flows are never modified)

- **White-box PGD** (autoencoder only): 20 steps, step size 2.5·ε/20, L∞ ball of radius ε around the
  original sample. Keeps the lowest-scoring iterate for each sample. ε is in
  standardized (z-score) units.
- **Random jitter:** one random ±ε change per controllable feature; no queries to the detector.
- **Random search:** 50 random ±ε perturbations per sample; keeps the one the detector scores
  as least anomalous (needs query access to the score).
- **Transfer:** PGD samples crafted against the autoencoder, then scored by the forest.

All attacks clip results to the observed per-feature range.

### Two attacker models

- **Unrestricted:** may change all 78 features (an upper bound on attacker strength; this includes
  features such as destination port and flag counts that a real attacker could not freely change).
- **Timing/size only:** may change 28 of 78 features whose names contain `IAT`, `Packet Length`
  or `Duration` (inter-arrival times, packet-length statistics, flow duration).

---

## Results

### 1. Autoencoder under white-box PGD (main result)

Recall on DDoS flows, mean ± std over 3 seeds. FPR stayed at 0.009 ± 0.001 for every setting.

| ε (z-score units) | Unrestricted (78 features) | Timing/size only (28 features) |
| ----------------- | -------------------------- | ------------------------------ |
| 0 (no attack)     | 0.438 ± 0.016              | 0.438 ± 0.016                  |
| 0.25              | 0.386 ± 0.043              | 0.410 ± 0.047                  |
| 0.5               | 0.349 ± 0.041              | 0.401 ± 0.054                  |
| 1.0               | 0.261 ± 0.053              | 0.365 ± 0.051                  |
| 2.0               | 0.154 ± 0.013              | 0.328 ± 0.076                  |

Reading the table:

- **Unrestricted attacker:** recall falls by about 40% (ε = 1) and 65% (ε = 2) relative to the baseline.
  The spread across seeds is small compared with this drop.
- **Timing/size-only attacker:** recall falls by about 17% (ε = 1) and 25% (ε = 2).
  At small ε the drop is about as large as the seed-to-seed spread, so only the larger-ε
  effect is suggestive, and with three seeds it is not statistically established.
- The AUROC dips and then rises as ε grows even while recall keeps falling
  (for example unrestricted: 0.778 at ε = 0.5, 0.887 at ε = 2). This is not
  explained here, so conclusions are based on recall at the fixed threshold.

**Why PGD and not single-step FGSM.** In an exploratory single-seed run, FGSM made the
unrestricted attack flows _more_ detectable at large ε (recall 0.985 at ε = 1, 1.000 at ε = 2),
likely because one large step overshoots and lands far from the benign data. PGD with 20 small
steps, keeping the best iterate, behaved as expected (recall never rises above baseline).
The FGSM runs are not part of the tables above.

### 2. Isolation Forest (negative result)

Recall on DDoS flows, mean ± std over 3 seeds. FPR was 0.010 for every setting.

| Attack                     | Unrestricted ε = 2 | Timing/size only ε = 2 |
| -------------------------- | ------------------ | ---------------------- |
| None (baseline)            | 0.047 ± 0.033      | 0.047 ± 0.033          |
| Random jitter              | 0.898 ± 0.029      | 0.172 ± 0.032          |
| Random search (50 queries) | 0.047 ± 0.033      | 0.026 ± 0.021          |
| Transfer from autoencoder  | 0.240 ± 0.139      | 0.049 ± 0.019          |

On this data the forest detects only about 5% of DDoS flows at a 1% false-positive rate, so there is
almost nothing for an attacker to evade. A separate baseline-only check with 20,000 rows per class
(seed 0) gave recall 0.029 and AUROC 0.756, consistent with this. Interpretation:

- **Random jitter raises recall** (0.047 → 0.898 unrestricted). This is not robustness. Only attack
  flows are jittered, and random noise across many features makes a flow look unusual to a
  forest. The comparison is unfair until the baseline detector is meaningful.
- **Random search cannot help** much here: it starts from the original sample, so recall cannot rise, and
  very few flows are detected to begin with.
- **Transfer did not work as an evasion:** autoencoder-crafted samples did not reduce the forest's recall.
  In the unrestricted case they became slightly more detectable (with a large spread across seeds).

I did not investigate why the forest performs poorly on this attack type (possible reasons, untested:
DDoS flows are not outliers in this feature space, or 78 raw heavy-tailed features dilute the signal).

---

## Limitations

- **One day, one attack type.** Only the Friday-afternoon DDoS file of CIC-IDS2017 was used.
  Nothing here says how the results would look for other attack types or datasets.
- **Three seeds.** Standard deviations are shown, but no significance tests were run.
  Timing/size-only effects at small ε are within noise.
- **Weak baseline.** The autoencoder detects only 43.8% of attacks at a 1% FPR, and the forest only
  4.7%. This limits how much evasion can be measured, and these are not tuned production detectors.
- **Feature-space attacks.** Perturbations are applied to flow features independently. Real flow
  features are computed from the same packets (e.g. mean and standard deviation of one set of
  lengths), so some perturbations here may not be realizable as actual traffic. The unrestricted attacker
  also changes ports and flag counts. Treat the numbers as upper bounds on attacker strength, not as a
  demonstration of an attack on real traffic.
- **ε is in standardized units.** Features in this dataset are heavy-tailed, so a given ε does not
  correspond to a physically meaningful change (e.g. a fixed number of milliseconds).
- **White-box assumption.** PGD assumes the attacker knows the autoencoder and its gradients.
  The black-box attacks (random jitter, random search) were run only against the Isolation Forest.
- **Evasion measured on attack flows only.** Benign flows were never perturbed, so these results do not
  show how a detector behaves when benign traffic is also noisy.
- **Data not included.** Download CIC-IDS2017 yourself (Canadian Institute for Cybersecurity,
  University of New Brunswick).
- **Earlier prototype.** An earlier synthetic-data detector reported that its anomaly component caught
  unseen SYN floods. That finding came from synthetic data and is not supported by the real-traffic result above.

---

## Reproduce

Tested with Python 3.9 on an Apple Silicon Mac (PyTorch 2.8.0, scikit-learn 1.6.1, pandas 2.3.3, NumPy 2.0.2).

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# smoke test (synthetic placeholder data; never report these numbers)
python run_ae_fgsm.py --synthetic
python run_iforest.py --synthetic

# autoencoder, PGD (repeat for --seed 0 1 2)
python run_ae_fgsm.py --csv "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv" \
  --max-rows 50000 --attack pgd --tag all --eps 0 0.25 0.5 1 2 --seed 0
python run_ae_fgsm.py --csv "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv" \
  --max-rows 50000 --attack pgd --tag timing \
  --controllable "IAT" "Packet Length" "Duration" --eps 0 0.25 0.5 1 2 --seed 0

# isolation forest (repeat for --seed 0 1 2)
python run_iforest.py --csv "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv" \
  --max-rows 50000 --tag all --seed 0
python run_iforest.py --csv "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv" \
  --max-rows 50000 --controllable "IAT" "Packet Length" "Duration" --tag timing --seed 0
```

Results are written to `results/` as CSV files (`ae_pgd_{all,timing}_seed*.csv`,
`if_{all,timing}_seed*.csv`). Averages across seeds can be computed with a short pandas
`groupby` on `eps`/`attack` (see the tables above).

## Repository layout

```
run_ae_fgsm.py     autoencoder training + FGSM/PGD evasion (--attack fgsm|pgd)
run_iforest.py     Isolation Forest + random / search / transfer attacks
src/data.py        CSV loader, benign train/val/test split, scaler, observed feature range
src/autoencoder.py autoencoder and anomaly score
src/fgsm.py        FGSM and the controllable-feature mask
src/pgd.py         PGD (keeps the best iterate per sample)
src/iforest.py     Isolation Forest wrapper
src/blackbox.py    random-jitter and random-search attacks
src/metrics.py     threshold at a fixed FPR, recall, AUROC
results/           CSV outputs
```

## Status

Work in progress. Next steps: a One-Class SVM baseline, a stronger black-box attack, evaluation on
CIC-DDoS2019 and other attack types, and a check of which features drive detection.
