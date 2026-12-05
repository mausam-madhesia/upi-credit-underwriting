"""Decision engine for the fictional lender "Kredo" (simulated — not a real company or deployment).

score(features) -> PD from LightGBM, approve/decline at the policy cutoff, and the top reason
codes from SHAP (the features that pushed this applicant's risk UP the most), in plain English.
"""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "models"
_eval = json.load(open(ROOT / "results" / "evaluation.json"))
POLICY_CUTOFF = _eval["policy_cutoff_pd"]  # highest approval rate with bad rate among approved <= 5% (test set)

REASONS = {
    "app_ext_mean": "Low average external credit score", "app_ext1": "Low external score #1",
    "app_ext2": "Low external score #2", "app_ext3": "Low external score #3",
    "app_credit_term": "Long repayment term relative to EMI", "app_ltv": "Loan large relative to goods price",
    "app_annuity_to_income": "High EMI burden vs income", "app_credit_to_income": "Loan large vs income",
    "app_age_years": "Age band with higher historical default", "app_years_employed": "Short employment history",
    "app_organization_type": "Employer sector with higher default", "app_occupation_type": "Occupation with higher default",
    "app_name_education_type": "Education level with higher default", "app_days_phone_change": "Recently changed phone number",
    "app_days_id_publish": "ID document issued recently", "app_days_registration": "Recently changed registration",
    "app_region_rating": "Region with higher default", "app_own_car": "No car ownership", "app_income": "Lower income",
    "app_credit": "Large loan amount", "app_annuity": "Large EMI", "app_goods_price": "Goods price",
    "app_name_income_type": "Income type with higher default", "app_bureau_enquiries_year": "Many recent credit enquiries",
    "bur_mean_debt_ratio": "High outstanding debt on bureau loans", "bur_days_since_last": "Recent new bureau credit",
    "bur_active_count": "Many active loans", "bur_overdue_count": "Overdue bureau loans", "bur_total_debt": "High total bureau debt",
    "bur_days_since_first": "Short credit history",
    "inst_total_paid": "Little completed repayment history", "inst_late_rate": "Late EMI payments",
    "inst_late_rate_12m": "Late EMI payments in last 12 months", "inst_late30_rate": "EMIs paid 30+ days late",
    "inst_underpaid_rate": "EMIs under-paid", "inst_underpaid_rate_12m": "EMIs under-paid in last 12 months",
    "inst_max_days_late": "Long worst-case payment delay", "inst_mean_days_late": "Average payment delay",
    "inst_mean_pay_ratio": "Paid less than instalment due", "inst_count": "Few repayments on record",
    "pos_mean_future_inst": "Many instalments still outstanding", "pos_max_dpd": "Days past due on POS loans",
    "prev_refused_count": "Previously refused applications", "prev_approved_rate": "Low past approval rate",
    "prev_days_since_last": "Very recent previous application", "prev_mean_ask_vs_got": "Got less than requested before",
    "cc_mean_util": "High credit-card utilisation", "cc_max_util": "Maxed-out credit card",
    "cc_paid_below_min_rate": "Card payments below minimum due", "cc_mean_atm_draw": "Heavy cash withdrawals on card",
}

POSITIVE = {
    "app_ext_mean": "Good average external credit score", "app_ext1": "Good external score #1",
    "app_ext2": "Good external score #2", "app_ext3": "Good external score #3",
    "app_credit_term": "Short repayment term", "app_annuity_to_income": "Comfortable EMI burden vs income",
    "app_credit_to_income": "Loan small vs income", "app_age_years": "Age band with lower historical default",
    "app_years_employed": "Long employment history", "inst_late_rate": "On-time EMI payments",
    "inst_late_rate_12m": "On-time EMI payments in last 12 months", "inst_underpaid_rate": "EMIs paid in full",
    "inst_underpaid_rate_12m": "EMIs paid in full in last 12 months", "inst_mean_pay_ratio": "Pays full instalment due",
    "inst_count": "Long repayment record", "inst_total_paid": "Substantial completed repayment history",
    "bur_mean_debt_ratio": "Low outstanding debt on bureau loans", "app_ltv": "Loan small relative to goods price",
}


class Engine:
    def __init__(self):
        self.model = lgb.Booster(model_file=str(M / "lgbm_full.txt"))
        self.cols = json.load(open(M / "features.json"))
        self.cat = dict(zip([c for c in self.cols if self._is_cat(c)], self.model.pandas_categorical))
        self.explainer = shap.TreeExplainer(self.model)

    @staticmethod
    def _is_cat(c):
        return c.startswith(("app_name_", "app_occupation", "app_organization"))

    def frame(self, feats: dict) -> pd.DataFrame:
        row = {c: feats.get(c, np.nan) for c in self.cols}
        X = pd.DataFrame([row])
        for c, cats in self.cat.items():
            X[c] = pd.Categorical([feats.get(c)], categories=cats)
        for c in X.columns:
            if c not in self.cat:
                X[c] = X[c].astype(float)
        return X

    def score(self, feats: dict, k=3):
        X = self.frame(feats)
        pd_ = float(self.model.predict(X)[0])
        sv = self.explainer.shap_values(X)
        sv = (sv[1] if isinstance(sv, list) else sv)[0]
        # Reason codes only cite data the applicant actually supplied; the combined effect of
        # missing fields is reported separately (a decline must never cite data we never had).
        given = np.array([feats.get(c) is not None and not (isinstance(feats.get(c), float) and np.isnan(feats.get(c)))
                          for c in self.cols])
        order = np.argsort(-sv)
        mk = lambda i: {"feature": self.cols[i], "reason": REASONS.get(self.cols[i], self.cols[i]),
                        "shap": round(float(sv[i]), 3)}
        reasons = [mk(i) for i in order if given[i] and sv[i] > 0][:k]
        helps = [dict(mk(i), reason=POSITIVE.get(self.cols[i], "Favourable: " + self.cols[i]))
                 for i in order[::-1] if given[i] and sv[i] < 0][:k]
        missing_effect = round(float(sv[~given].sum()), 3)
        return {"pd": round(pd_, 4), "decision": "APPROVE" if pd_ <= POLICY_CUTOFF else "DECLINE",
                "cutoff": POLICY_CUTOFF, "risk_reasons": reasons, "positive_factors": helps,
                "missing_data_effect_logodds": missing_effect, "fields_supplied": int(given.sum())}
