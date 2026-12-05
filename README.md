# UPI Credit Underwriting Engine

A credit-scoring and decision engine for **new-to-credit** borrowers: people a lender cannot score from a credit bureau, the customers that Credit Line on UPI and Account Aggregator data are meant to reach.

- **Model:** LightGBM, with a classic Weight-of-Evidence logistic scorecard as the baseline. Trained on the **real** [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) dataset: 307,511 loans, 8.07% default rate, 7 linked tables.
- **Decisions:** approve or decline at a policy cut-off set from the lender's risk appetite, with SHAP reason codes for each decision ("why was I declined?").
- **Risk dashboard:** the trade-off between approval rate and default rate / expected loss, a calibration table, and a fairness audit.
- **UPI / Account Aggregator module:** turns an AA-style bank statement into cash-flow features, model inputs and policy rules. **All UPI/AA data in this repo is synthetic**, because there is no public labelled UPI lending dataset.
- **Live demo:** https://kredo-underwriting.streamlit.app — Streamlit console for **"Kredo", a fictional lender**. Run it with `streamlit run app.py`.

> Kredo is a made-up name used for the demo. This project is not affiliated with, deployed at, or used by any real lender.

## Why this matters

- **India now lends on cash-flow data at scale.** Sahamati reported in September 2026 that the Account Aggregator network had passed 500 million fulfilled consents. It credits AA with enabling ₹3.82 lakh crore of lending in FY26, and says over 310 million accounts have been linked by customers ([Sahamati, 2 Sep 2026](https://sahamati.org.in/?p=1274421)).
- **Credit Line on UPI** lets banks offer pre-sanctioned credit lines that are used directly through UPI ([NPCI](https://npci.org.in/what-we-do/credit-line-on-upi/product-overview)). Underwriting these small-ticket lines means using UPI transaction signals such as declines for insufficient funds ([EY India](https://www.ey.com/en_in/insights/consulting/how-recent-changes-to-upi-are-helping-fill-india-s-credit-gap)).
- **The hard part is the thin-file customer.** A bureau score says little about someone with no bureau history. This project measures how much **repayment and cash-flow behaviour** adds for exactly those applicants.

## Results (held-out test set: 46,127 applicants, never seen in training or tuning)

| Model | AUC (all) | Gini | KS | AUC (new-to-credit, n = 6,572) |
|---|---|---|---|---|
| WoE logistic scorecard (all features) | 0.769 | 0.538 | 0.408 | 0.759 |
| LightGBM: application form only | 0.768 | 0.536 | 0.402 | 0.754 |
| LightGBM: + bureau | 0.773 | 0.547 | 0.409 | 0.754 |
| **LightGBM: + repayment behaviour (full)** | **0.787** | **0.574** | **0.437** | **0.785** |

![ablation](docs/01_ablation_auc.png)

**Key findings**

1. **Bureau data does nothing for new-to-credit applicants** (0.754 → 0.754), as you would expect, since they have no bureau record. **Repayment-behaviour data adds +0.031 AUC for them** (bootstrap 95% CI +0.019 to +0.043). This is the case for alternative data, measured.
2. **LightGBM vs the scorecard:** +0.018 AUC overall (95% CI +0.014 to +0.022) and +0.026 for new-to-credit applicants (CI +0.016 to +0.036).
3. **Business impact at the same 80% approval rate:** the default rate among approved loans falls from 4.67% with the scorecard to 4.34% with LightGBM. LightGBM declines 57.0% of eventual defaulters, against 53.7% for the scorecard.
4. **Risk-appetite policy:** with a ceiling of 5% defaults among approved loans, LightGBM can approve **85%** of applicants (4.90% default rate). The scorecard can approve only **80%**. The resulting PD cut-off is 0.147.
5. **Calibrated:** predicted PD tracks the actual default rate in every decile. The safest decile defaults at 0.7% and the riskiest at 30.1%, 3.7× the average.

![approval vs bad rate](docs/02_approval_vs_bad_rate.png)
![calibration](docs/03_calibration_deciles.png)

### What drives decisions (SHAP)
![shap](docs/04_shap_importance.png)

External bureau-like scores dominate. Next come repayment history (`inst_total_paid`, `inst_late_rate_12m`), loan structure (term, LTV) and outstanding debt. Each decision returns the top 3 features pushing risk **up** as reason codes. Reason codes only cite data the applicant actually supplied, and the combined effect of missing fields is reported separately.

### Fairness audit (at the 0.147 policy cut-off)

| Group | Actual default rate | Approval rate | Approval among good payers | Default rate among approved |
|---|---|---|---|---|
| Women | 6.96% | 87.4% | 89.8% | 4.43% |
| Men | 10.23% | 80.3% | 84.1% | 5.91% |
| Age < 25 | 12.20% | 69.9% | 74.4% | 6.53% |
| Age 55+ | 5.41% | 93.9% | 95.2% | 4.09% |

- Gender is **not** a model input. The gender approval ratio (lowest / highest) is 0.92, above the common 0.8 "four-fifths" screen. Age **is** an input, and the age approval ratio is 0.745, below that screen.
- **Removing age from the model made the age gap worse:** the ratio fell from 0.745 to 0.708, and AUC fell from 0.787 to 0.785. Age is carried by proxies such as employment length and registration age. "Fairness through unawareness" does not work here. A real fix would be a deliberate policy choice, for example a separate cut-off or a second-look process for young thin-file applicants, accepted by the risk committee with its cost.

![fairness](docs/05_fairness_age.png)

## UPI / Account Aggregator module (synthetic)

`src/upi_aa.py` generates **synthetic** 12-month AA-style bank statements (loosely following the ReBIT DEPOSIT schema) for three personas: a steady salaried borrower, a gig delivery partner, and a stressed borrower. It then:

1. **Extracts cash-flow features:** average monthly inflow, income volatility, months with no income, EMI bounce rate, bounces in the last 3 months, UPI transactions per month, debit/credit ratio, and minimum balance.
2. **Maps only ratio and behaviour features into the model:** FOIR including the new EMI, loan/income, term, and EMI late/under-paid rates. Home Credit's money amounts are in an unstated foreign currency, so **absolute INR amounts are deliberately not fed in**.
3. **Applies a policy overlay** of hard rules a credit team would set: 2+ EMI bounces in 3 months, 2+ months with no income, or inflow below ₹15k. The final decision is a decline if the model or any rule declines.

In the demo, the "stressed borrower" persona passes the model (PD 12.4%, under the 14.7% cut-off) but is **declined by the bounce rule**. This is exactly why lenders layer rules on top of models.

**Limitation:** the model has never seen real UPI data. The module shows the *interface*, not a validated UPI model. With labelled AA data, v2 would retrain on cash-flow features directly.

## How a UPI credit-line flow would use this

```
User taps "Get credit line" in UPI app
  → AA consent (bank statements, 12 months)  → cashflow_features()
  → bureau pull (if any)                     → merged feature vector
  → Engine.score(): PD + reason codes        → policy_overlay()
  → APPROVE: limit sized to FOIR headroom, line visible in the UPI app via NPCI rails
  → DECLINE: reason codes shown to the user (adverse-action explanation)
```

## Repo layout

```
src/features.py          7 Home Credit tables → 69 applicant-level features
src/train.py             WoE scorecard + LightGBM ablation, stratified 70/15/15 split
src/evaluate.py          bootstrap CIs, deciles, approval curves, fairness, SHAP
src/fairness_ablation.py retrain without age
src/decision.py          Engine: PD → decision + reason codes
src/upi_aa.py            SYNTHETIC AA/UPI generator, cash-flow features, overlay rules
src/make_charts.py       charts in docs/
app.py                   Streamlit console
docs/one_pager.pdf       1-page summary
results/                 all metrics as CSV/JSON
models/                  trained LightGBM + scorecard
```

**Reproduce:** download the 7 CSVs from Kaggle into `data/raw/` (the data is not redistributed here, per the competition rules), then run `python src/features.py && python src/train.py && python src/evaluate.py && python src/fairness_ablation.py && python src/make_charts.py`. The whole pipeline takes about 10 minutes on 2 CPUs.

## Limitations (stated honestly)

- **No out-of-time test.** Home Credit has no application dates, so the split is stratified-random. Real models must be validated on later vintages, because drift is the main risk.
- **Not Indian data.** Home Credit's borrowers are in other emerging markets. The *method* transfers; the *coefficients* would need re-fitting on Indian AA/bureau data.
- **External scores dominate.** `EXT_SOURCE_*` are undisclosed third-party scores. A truly thin-file product would not always have them.
- **Small thin-file slice.** Only 358 test applicants have neither a bureau record nor any prior repayment history (6.4% default rate). AUC on that slice (0.84) is noisy.
- **LGD 45% and EAD = loan amount** are assumptions used for expected loss, not estimates.
- The policy rules and their thresholds are illustrative.

## v2

Out-of-time validation and PSI drift monitoring; reject inference; a profit-based cut-off (interest margin vs loss) in place of a bad-rate ceiling; monotonic constraints so reason codes always point the intuitive way; credit-limit sizing from cash-flow headroom; a model retrained on real (consented) AA data.
