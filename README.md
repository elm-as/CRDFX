<div align="center">

# CRDFX - Card Fraud Sequences, Leakage Audit & Cost-Sensitive Alerting
### IEEE-CIS Card-Not-Present Transactions: Card-Holder Reconstruction, Past-Only Velocity Features, Live-Replay Leakage Test & Fraud-Dollar Alert Economics

<br/>

![Data](https://img.shields.io/badge/Data-IEEE--CIS%20590k%20Transactions-0F2942?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Model-LightGBM%20Out--of--Time-0F766E?style=flat-square)
![PR-AUC](https://img.shields.io/badge/Test%20PR--AUC-0.537-0F766E?style=flat-square)
![Leakage](https://img.shields.io/badge/Full--History%20Lift-Lost%20Live-B91C1C?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

<br/>

**A card-fraud system on 590,540 real e-commerce transactions that asks two production questions: do card-holder history features help once they are built without peeking at the future, and how many alerts should a fraud team actually work given what each review and each false decline costs?**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>590,540</h2><sub>transactions, 3.50% fraud, 182 days</sub></td>
<td align="center"><h2>217,850</h2><sub>reconstructed card-holders</sub></td>
<td align="center"><h2>0.537</h2><sub>test PR-AUC, transaction model (AUC 0.908)</sub></td>
<td align="center"><h2>0.556 → 0.531</h2><sub>full-history model: offline vs live replay</sub></td>
<td align="center"><h2>72.7%</h2><sub>fraud $ stopped at cost-optimal threshold</sub></td>
<td align="center"><h2>$251.9k</h2><sub>net savings on the 31-day test window</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Protocol](#problem--protocol)
2. [System Architecture](#system-architecture)
3. [Features, Models & Hyperparameters](#features-models--hyperparameters)
4. [Out-of-Time Detection & Leakage Audit](#out-of-time-detection--leakage-audit)
5. [Cost-Sensitive Alert Policies](#cost-sensitive-alert-policies)
6. [Visual Evidence & Interactive Dashboard](#visual-evidence--interactive-dashboard)
7. [Quickstart & Reproduction](#quickstart--reproduction)
8. [Scientific Conclusion](#scientific-conclusion)

---

## Problem & Protocol

Card-not-present fraud is decided in milliseconds, on the transaction alone plus whatever the bank already knows about the card. Two shortcuts make offline fraud models look better than they will be in production:

- **Random splits** mix future fraud patterns into training. `CRDFX` splits by time only: train on days `0–119`, early-stop on days `120–144`, skip one week (labels of recent transactions arrive late), test on days `152–182`.
- **Full-history aggregates** (mean amount, number of transactions, number of e-mail domains per card-holder over the whole file) were the decisive "magic features" of the IEEE-CIS competition. In production they can only be computed on the past. `CRDFX` trains a model on them as published, then **replays it live**: same trained model, but each aggregate recomputed with the transactions known at that instant.

The alert threshold is then set on money, not on a metric: every alert costs a review (`$4`), every false alarm adds customer friction (`$6`), every fraud caught saves its amount.

---

## System Architecture

```mermaid
flowchart LR
    A["train_transaction + train_identity (Kaggle IEEE-CIS)"] --> B["Card-holder id: card1 + addr1 + (day - D1)"]
    B --> C["Past-only features: 1h/24h/7d velocity, recency, amount vs past mean"]
    B --> D["Full-history aggregates + as-of-now live replay"]
    C --> E["LightGBM base / causal / full-history, chronological early stopping"]
    D --> E
    E --> F["Out-of-time test days 152-182, PR-AUC & 1% budget recall"]
    E --> G["Threshold maximizing validation net savings"]
    F --> H["300 DPI PNGs & Plotly dashboard"]
    G --> H

    style A fill:#F1F5F9,stroke:#0F2942,color:#0F172A
    style C fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style D fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
    style G fill:#FEF3C7,stroke:#B45309,color:#0F172A
```

---

## Features, Models & Hyperparameters

| Feature set | Content | Count |
|---|---|---:|
| **Base (transaction)** | Amount, cents, hour, product, card / address / e-mail fields, Vesta `C` counts, `D` time deltas, `M` matches, selected `V` columns, device and identity fields | 50 |
| **+ Causal sequence** | Prior transactions of the card-holder, counts in the last 1 h / 24 h / 7 days, card1 count in 24 h, seconds since previous transaction, past mean amount, amount / past mean, repeats of the same amount | 59 |
| **+ Full-history** | Card-holder count, mean, std of amount and number of e-mail domains over the whole file; card1 total count | 64 |

| Parameter | Value |
|---|---|
| Split | train days 0–119 (410,601), validation 120–144 (71,578), gap 145–151, test 152–182 (89,326) |
| LightGBM | learning rate 0.04, 127 leaves, min child 100, feature fraction 0.6, bagging 0.8, L2 2.0, early stop 150 on validation AUC |
| Economics | review cost $4 per alert, friction $6 per false alarm, threshold grid 0.01–0.95 |

---

## Out-of-Time Detection & Leakage Audit

| Model (test days 152–182) | ROC-AUC | PR-AUC | Recall @ 1% alerts | Fraud $ recall @ 1% |
|---|---:|---:|---:|---:|
| **LightGBM base (transaction only)** | **0.9076** | **0.5372** | 25.27% | 14.29% |
| LightGBM + causal card-holder sequence | 0.9038 | 0.5259 | 24.95% | 15.12% |
| LightGBM + full-history aggregates (offline) | 0.9165 | 0.5558 | 25.18% | 15.91% |
| Same full-history model, replayed live | 0.9095 | 0.5308 | 24.98% | 15.09% |

The full-history model's ROC-AUC drops by `0.011` on validation and `0.007` on test once its aggregates are computed as of the transaction time, and its PR-AUC falls below the plain transaction model.

---

## Cost-Sensitive Alert Policies

Causal model, test window (`$477.4k` of fraud in total):

| Policy | Alert rate | Precision | Fraud count recall | Fraud $ recall | Net savings |
|---|---:|---:|---:|---:|---:|
| **Cost-optimal threshold 0.025 (set on validation)** | 12.21% | 21.11% | 73.96% | **72.73%** | **$251,893** |
| Top 0.5% alert budget | 0.50% | 90.83% | 13.04% | 7.32% | $32,919 |
| Top 1% alert budget | 1.00% | 86.91% | 24.95% | 15.12% | $67,877 |
| Top 2% alert budget | 2.00% | 70.51% | 40.46% | 31.35% | $139,330 |
| Top 5% alert budget | 5.00% | 40.00% | 57.39% | 53.37% | $220,835 |

---

## Visual Evidence & Interactive Dashboard

- **Interactive Plotly Dashboard** (daily frauds vs alerts, savings curve): [`artifacts/dashboard.html`](artifacts/dashboard.html)
- **Executed Notebook**: [`notebooks/crdfx_card_fraud_sequence_study.ipynb`](notebooks/crdfx_card_fraud_sequence_study.ipynb)

<div align="center">
  <img src="images/crdfx_pr_curves_leakage.png" alt="PR curves and leakage" width="95%"/>
  <br/>
  <sub>Figure 1: Out-of-time precision-recall curves, and the full-history model scored offline vs replayed live.</sub>
</div>
<br/>
<div align="center">
  <img src="images/crdfx_alert_economics.png" alt="Alert economics" width="95%"/>
  <br/>
  <sub>Figure 2: Validation net-savings curve with the chosen threshold, and test outcome of each alert policy.</sub>
</div>
<br/>
<div align="center">
  <img src="images/crdfx_sequence_feature_gain.png" alt="Feature gain" width="75%"/>
  <br/>
  <sub>Figure 3: Top 20 features of the causal model; card-holder sequence features in red.</sub>
</div>

---

## Quickstart & Reproduction

```powershell
kaggle competitions download -c ieee-fraud-detection -f train_transaction.csv -p data/raw
kaggle competitions download -c ieee-fraud-detection -f train_identity.csv -p data/raw
# unzip both files into data/raw/
.\run.ps1
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pytest -v
```

The full run (three boosters on 590k rows) takes about 15 minutes on a laptop CPU.

---

## Scientific Conclusion

1. **Card-holder history adds nothing once built honestly.** Past-only velocity, recency and amount-deviation features do not improve test PR-AUC (0.526 vs 0.537 for the transaction model). Vesta's anonymised `C` (counts) and `D` (time deltas) columns already carry the card-holder's history, and `V258` and `C1` dominate every model.
2. **The competition's winning lift was mostly look-ahead.** Full-history aggregates raise offline PR-AUC to 0.556. Replayed with the aggregates a live system would actually have, the same model drops to 0.531, below the plain transaction model. A feature that summarises a card-holder's whole file uses transactions that have not happened yet.
3. **The right number of alerts is an economic choice.** With a $4 review and $6 of friction per false alarm, the threshold that maximises validation savings reviews 12% of transactions and stops 73% of fraud dollars, saving $252k over a month. A 1% budget is far more precise (87%) but stops only 15% of fraud dollars; the 5% budget recovers most of the value (88% of the optimum's savings) with 60% fewer reviews.

Limitations: the card-holder id is a reconstruction (no true card id is published), labels follow Vesta's rule that later transactions of a charged-back card are also flagged, the review and friction costs are assumptions, and only the public training file is used (the Kaggle test labels are hidden).
