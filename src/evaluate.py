"""Evaluation beyond AUC: bootstrap CIs, thin-file slice, decile table, approval-vs-loss trade-off,
fairness audit, SHAP reason codes. Everything on the held-out TEST set from train.py.

Assumptions (labelled everywhere they are used):
  LGD = 45%  — Basel II foundation-IRB supervisory LGD for senior unsecured exposures.
  EAD = sanctioned loan amount (AMT_CREDIT); no amortisation.
"""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from pathlib import Path
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
P, R, M = ROOT / "data" / "processed", ROOT / "results", ROOT / "models"
LGD = 0.45
rng = np.random.default_rng(42)


def boot_auc_diff(y, a, b, n=1000):
    idx = np.arange(len(y)); d = []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        if y[s].min() == y[s].max():
            continue
        d.append(roc_auc_score(y[s], a[s]) - roc_auc_score(y[s], b[s]))
    d = np.array(d)
    return {"diff": round(float(roc_auc_score(y, a) - roc_auc_score(y, b)), 4),
            "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}


def approval_curve(df, pcol):
    rows = []
    d = df.sort_values(pcol)
    n = len(d)
    for ar in np.arange(0.30, 1.0001, 0.05):
        k = int(round(ar * n)); a = d.iloc[:k]
        rows.append({"approval_rate": round(ar, 2), "cutoff_pd": round(float(a[pcol].max()), 4),
                     "bad_rate_approved": round(float(a.TARGET.mean()), 4),
                     "expected_loss_pct_of_book": round(float((a[pcol] * LGD * a.app_credit).sum() / a.app_credit.sum()), 4),
                     "realised_loss_pct_of_book": round(float((a.TARGET * LGD * a.app_credit).sum() / a.app_credit.sum()), 4),
                     "defaulters_caught_pct": round(float(1 - a.TARGET.sum() / d.TARGET.sum()), 4)})
    return pd.DataFrame(rows)


def main():
    f = pd.read_parquet(P / "features.parquet")
    prot = pd.read_parquet(P / "protected.parquet")
    t = pd.read_parquet(R / "test_predictions.parquet")
    t = t.merge(f[["SK_ID_CURR", "app_credit", "inst_count", "prev_count"]], on="SK_ID_CURR").merge(prot, on="SK_ID_CURR")
    y = t.TARGET.values
    out = {}

    ntc = t.new_to_credit.values == 1
    out["auc_gain_lgbm_vs_scorecard_all"] = boot_auc_diff(y, t.p_lgbm.values, t.p_scorecard.values)
    out["auc_gain_lgbm_vs_scorecard_ntc"] = boot_auc_diff(y[ntc], t.p_lgbm.values[ntc], t.p_scorecard.values[ntc])
    out["auc_gain_repayment_features_ntc"] = boot_auc_diff(y[ntc], t.p_lgbm.values[ntc], t.p_lgbm_app_only.values[ntc])
    # truly thin file: no bureau AND no prior repayment history with the lender
    thin = ntc & t.inst_count.isna().values
    out["thin_file"] = {"n": int(thin.sum()), "bad_rate": round(float(y[thin].mean()), 4),
                        "auc_lgbm": round(roc_auc_score(y[thin], t.p_lgbm[thin]), 4),
                        "auc_scorecard": round(roc_auc_score(y[thin], t.p_scorecard[thin]), 4)}

    # decile / calibration table
    t["decile"] = pd.qcut(t.p_lgbm.rank(method="first"), 10, labels=range(1, 11))
    dec = t.groupby("decile", observed=True).agg(n=("TARGET", "size"), mean_pd=("p_lgbm", "mean"),
                                                 actual_bad_rate=("TARGET", "mean")).reset_index()
    dec["lift_vs_avg"] = dec.actual_bad_rate / y.mean()
    dec.round(4).to_csv(R / "decile_table.csv", index=False)

    # approval vs loss
    cl, cs = approval_curve(t, "p_lgbm"), approval_curve(t, "p_scorecard")
    cl.to_csv(R / "approval_curve_lgbm.csv", index=False); cs.to_csv(R / "approval_curve_scorecard.csv", index=False)
    at = lambda c, ar: c.loc[(c.approval_rate - ar).abs().idxmin()].to_dict()
    out["at_80pct_approval"] = {"lgbm": at(cl, 0.80), "scorecard": at(cs, 0.80)}
    # policy: highest approval rate keeping bad rate among approved <= 5%
    pol = cl[cl.bad_rate_approved <= 0.05].iloc[-1].to_dict()
    pol_s = cs[cs.bad_rate_approved <= 0.05].iloc[-1].to_dict()
    out["policy_bad_rate_le_5pct"] = {"lgbm": pol, "scorecard": pol_s}
    cutoff = pol["cutoff_pd"]
    out["policy_cutoff_pd"] = cutoff

    # fairness audit at the policy cutoff (gender + age are NOT used... gender excluded; age IS a model feature)
    t["approved"] = (t.p_lgbm <= cutoff).astype(int)
    t["age_band"] = pd.cut(t.age_years, [0, 25, 35, 45, 55, 100], labels=["<25", "25-35", "35-45", "45-55", "55+"])
    fair = []
    for col in ["gender", "age_band"]:
        for g, d in t[t.gender != "XNA"].groupby(col, observed=True):
            good = d[d.TARGET == 0]
            fair.append({"attribute": col, "group": str(g), "n": len(d), "actual_bad_rate": round(d.TARGET.mean(), 4),
                         "approval_rate": round(d.approved.mean(), 4),
                         "approval_rate_among_good_payers": round(good.approved.mean(), 4),
                         "bad_rate_among_approved": round(d[d.approved == 1].TARGET.mean(), 4),
                         "auc": round(roc_auc_score(d.TARGET, d.p_lgbm), 4)})
    fair = pd.DataFrame(fair); fair.to_csv(R / "fairness.csv", index=False)
    for col in ["gender", "age_band"]:
        s = fair[fair.attribute == col]
        out[f"fairness_{col}_approval_ratio_min_over_max"] = round(float(s.approval_rate.min() / s.approval_rate.max()), 3)

    # SHAP
    model = lgb.Booster(model_file=str(M / "lgbm_full.txt"))
    cols = json.load(open(M / "features.json"))
    X = f.set_index("SK_ID_CURR").loc[t.SK_ID_CURR, cols]
    samp = X.sample(5000, random_state=42)
    sv = shap.TreeExplainer(model).shap_values(samp)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.Series(np.abs(sv).mean(0), index=cols).sort_values(ascending=False)
    imp.round(5).to_csv(R / "shap_importance.csv", header=["mean_abs_shap"])
    np.save(R / "shap_sample_values.npy", sv); samp.to_parquet(R / "shap_sample_X.parquet")
    out["top10_shap"] = imp.head(10).round(4).to_dict()

    json.dump(out, open(R / "evaluation.json", "w"), indent=2, default=float)
    print(json.dumps(out, indent=1, default=float))
    print(dec.round(4)); print(fair)


if __name__ == "__main__":
    main()
