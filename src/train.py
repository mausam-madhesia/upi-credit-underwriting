"""Train + evaluate: WoE logistic scorecard (baseline) vs LightGBM, with feature-group ablation.

Split: stratified 70 / 15 / 15 (train / valid / test), seed 42. Home Credit has no application
date, so a true out-of-time split is impossible — stated as a limitation.
All reported numbers are on the untouched TEST set.
"""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
R = ROOT / "results"; R.mkdir(exist_ok=True)
M = ROOT / "models"; M.mkdir(exist_ok=True)
SEED = 42


def ks(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metrics(y, p):
    auc = roc_auc_score(y, p)
    return {"auc": round(auc, 4), "gini": round(2 * auc - 1, 4), "ks": round(ks(y, p), 4),
            "brier": round(brier_score_loss(y, p), 4), "n": int(len(y)), "bad_rate": round(float(y.mean()), 4)}


# ---------- WoE scorecard ----------
class WoEScorecard:
    """Quantile-bin numerics (10 bins + missing), WoE-encode, L2 logistic regression.
    Classic bank scorecard: monotone-ish, fully explainable as points per attribute."""

    def __init__(self, bins=10):
        self.bins = bins

    def _bin(self, s, col):
        if col in self.cat_cols:
            return s.astype(str)
        b = pd.cut(s, self.edges[col], include_lowest=True).astype(str)
        return b.where(s.notna(), "MISSING")

    def fit(self, X, y):
        self.cat_cols = [c for c in X.columns if str(X[c].dtype) == "category"]
        self.edges, self.woe, self.iv = {}, {}, {}
        for c in X.columns:
            if c not in self.cat_cols:
                q = np.unique(np.nanquantile(X[c].astype(float), np.linspace(0, 1, self.bins + 1)))
                q[0], q[-1] = -np.inf, np.inf
                self.edges[c] = q
            b = self._bin(X[c], c)
            t = pd.crosstab(b, y)
            good, bad = t.get(0, 0) + 0.5, t.get(1, 0) + 0.5
            dg, db = good / good.sum(), bad / bad.sum()
            w = np.log(dg / db)
            self.woe[c] = w.to_dict()
            self.iv[c] = float(((dg - db) * w).sum())
        self.lr = LogisticRegression(C=0.1, max_iter=2000)
        self.lr.fit(self.transform(X), y)
        return self

    def transform(self, X):
        return np.column_stack([self._bin(X[c], c).map(self.woe[c]).fillna(0).values for c in X.columns])

    def predict_proba(self, X):
        return self.lr.predict_proba(self.transform(X))[:, 1]


GROUPS = {
    "application only": ("app_",),
    "+ bureau": ("app_", "bur_"),
    "+ repayment behaviour (full)": ("app_", "bur_", "prev_", "inst_", "pos_", "cc_"),
}
LGB_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=100,
                  feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, reg_lambda=5,
                  verbose=-1, seed=SEED, n_jobs=2)


def fit_lgb(Xtr, ytr, Xva, yva):
    dtr, dva = lgb.Dataset(Xtr, ytr), lgb.Dataset(Xva, yva)
    return lgb.train(LGB_PARAMS, dtr, 5000, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(150, verbose=False)])


def main():
    df = pd.read_parquet(P / "features.parquet")
    y = df.TARGET.values
    idx = np.arange(len(df))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=SEED)
    np.save(P / "split_test_idx.npy", te)
    feats = [c for c in df.columns if c.startswith(GROUPS["+ repayment behaviour (full)"])]
    ntc_te = df.new_to_credit.values[te] == 1
    out = {"split": {"train": len(tr), "valid": len(va), "test": len(te)}, "models": {}}

    # Baseline scorecard on full feature set
    sc = WoEScorecard().fit(df.iloc[tr][feats], y[tr])
    p_sc = sc.predict_proba(df.iloc[te][feats])
    out["models"]["WoE logistic scorecard"] = {"all": metrics(y[te], p_sc), "new_to_credit": metrics(y[te][ntc_te], p_sc[ntc_te])}
    iv = pd.Series(sc.iv).sort_values(ascending=False)
    iv.to_csv(R / "information_value.csv", header=["iv"])
    joblib.dump(sc, M / "scorecard.joblib")
    print("scorecard", out["models"]["WoE logistic scorecard"])

    # LightGBM ablation
    preds = {}
    for name, prefixes in GROUPS.items():
        cols = [c for c in df.columns if c.startswith(prefixes)]
        m = fit_lgb(df.iloc[tr][cols], y[tr], df.iloc[va][cols], y[va])
        p = m.predict(df.iloc[te][cols], num_iteration=m.best_iteration)
        preds[name] = p
        out["models"][f"LightGBM — {name}"] = {"all": metrics(y[te], p), "new_to_credit": metrics(y[te][ntc_te], p[ntc_te]),
                                               "n_features": len(cols), "trees": m.best_iteration}
        print(name, out["models"][f"LightGBM — {name}"])
        if name.endswith("(full)"):
            m.save_model(str(M / "lgbm_full.txt"), num_iteration=m.best_iteration)
            json.dump(cols, open(M / "features.json", "w"))

    pd.DataFrame({"SK_ID_CURR": df.SK_ID_CURR.values[te], "TARGET": y[te], "new_to_credit": ntc_te.astype(int),
                  "p_scorecard": p_sc, "p_lgbm": preds["+ repayment behaviour (full)"],
                  "p_lgbm_app_only": preds["application only"]}).to_parquet(R / "test_predictions.parquet")
    json.dump(out, open(R / "metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
