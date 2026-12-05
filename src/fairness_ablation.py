"""Does dropping age from the model change accuracy or the age gap? Same split/params as train.py."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from train import fit_lgb, GROUPS, SEED, P, R

df = pd.read_parquet(P / "features.parquet")
prot = pd.read_parquet(P / "protected.parquet")
y = df.TARGET.values
idx = np.arange(len(df))
tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=SEED)
cols = [c for c in df.columns if c.startswith(GROUPS["+ repayment behaviour (full)"]) and c != "app_age_years"]
m = fit_lgb(df.iloc[tr][cols], y[tr], df.iloc[va][cols], y[va])
p = m.predict(df.iloc[te][cols], num_iteration=m.best_iteration)

age = prot.age_years.values[te]
band = pd.cut(age, [0, 25, 35, 45, 55, 100], labels=["<25", "25-35", "35-45", "45-55", "55+"])
cut = np.quantile(p, 0.85)  # same 85% overall approval as the policy
appr = pd.Series(p <= cut).groupby(band, observed=True).mean()
good = y[te] == 0
appr_good = pd.Series((p <= cut)[good]).groupby(band[good], observed=True).mean()
out = {"auc_without_age": round(roc_auc_score(y[te], p), 4),
       "approval_rate_by_age_band": appr.round(4).to_dict(),
       "approval_among_good_by_age_band": appr_good.round(4).to_dict(),
       "age_approval_ratio_min_over_max": round(float(appr.min() / appr.max()), 3)}
json.dump(out, open(R / "fairness_ablation_no_age.json", "w"), indent=2)
print(out)
