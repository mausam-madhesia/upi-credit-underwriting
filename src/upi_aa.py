"""*** SYNTHETIC DATA ONLY ***
Simulated Account Aggregator (AA) bank-statement feeds with UPI transactions, for the fictional
lender "Kredo". No real person's data. Used to show how an AA/UPI feed plugs into the scoring
interface — it is NOT used to train or validate the model (no labelled real UPI data exists publicly).

Flow:  AA FI data (JSON, loosely following the ReBIT DEPOSIT schema: transactions with
       type/mode/amount/narration/valueDate/currentBalance)
   ->  cashflow_features()   : cash-flow signals in INR
   ->  to_model_features()   : only RATIO / BEHAVIOUR features are mapped into the Home Credit
                               model (its money amounts are in a different, unstated currency,
                               so absolute INR amounts are NOT fed in — they are left missing)
   ->  policy_overlay()      : hard cash-flow rules a credit team would layer on top of the model
"""
import numpy as np
import pandas as pd
from datetime import date, timedelta

PERSONAS = {
    "Salaried, steady (synthetic)": dict(salary=55000, salary_jitter=0.0, salary_miss_p=0.0, emi=9000, bounce_p=0.0,
                                         spend_ratio=0.70, upi_per_month=60, gig=False, age=31, years_emp=5),
    "Gig delivery partner (synthetic)": dict(salary=26000, salary_jitter=0.35, salary_miss_p=0.0, emi=4500, bounce_p=0.08,
                                             spend_ratio=0.85, upi_per_month=140, gig=True, age=24, years_emp=1.5),
    "Stressed borrower (synthetic)": dict(salary=32000, salary_jitter=0.15, salary_miss_p=0.17, emi=11000, bounce_p=0.35,
                                          spend_ratio=0.95, upi_per_month=90, gig=False, age=27, years_emp=2),
}


def generate_statement(persona: str, months=12, seed=7) -> dict:
    """Return an AA-style FI payload for one synthetic customer."""
    p, rng = PERSONAS[persona], np.random.default_rng(seed)
    start, bal, txns = date(2025, 12, 1), 8000.0, []

    def add(d, typ, amt, mode, narr):
        nonlocal bal
        bal += amt if typ == "CREDIT" else -amt
        txns.append({"type": typ, "mode": mode, "amount": round(amt, 2), "narration": narr,
                     "valueDate": d.isoformat(), "currentBalance": round(bal, 2)})

    for m in range(months):
        m0 = (start.replace(day=1) + timedelta(days=31 * m)).replace(day=1)
        if p["gig"]:  # many small payouts through the month
            for _ in range(rng.integers(18, 26)):
                add(m0 + timedelta(days=int(rng.integers(0, 28))), "CREDIT",
                    p["salary"] / 22 * rng.lognormal(0, p["salary_jitter"]), "UPI", "UPI/PAYOUT/aggregator")
        elif rng.random() >= p["salary_miss_p"]:
            add(m0 + timedelta(days=1), "CREDIT", p["salary"] * rng.lognormal(0, p["salary_jitter"]), "NEFT", "SALARY")
        # EMI via NACH on the 5th — bounces if balance too low or random stress
        d = m0 + timedelta(days=4)
        if bal < p["emi"] or rng.random() < p["bounce_p"]:
            add(d, "DEBIT", 590, "OTHERS", "NACH RETURN CHARGES - EMI BOUNCE")
        else:
            add(d, "DEBIT", p["emi"], "OTHERS", "NACH/EMI/loan")
        spend = p["salary"] * p["spend_ratio"] - p["emi"]
        n = int(p["upi_per_month"] * rng.uniform(0.8, 1.2))
        for amt in rng.dirichlet(np.ones(n)) * max(spend, 2000):
            add(m0 + timedelta(days=int(rng.integers(2, 28))), "DEBIT", float(amt), "UPI", "UPI/P2M/merchant")
        add(m0 + timedelta(days=10), "DEBIT", 799, "UPI", "UPI/BILLPAY/mobile")
    txns.sort(key=lambda t: t["valueDate"])
    return {"SYNTHETIC": True, "fiType": "DEPOSIT", "persona": persona,
            "profile": {"age": p["age"], "yearsEmployed": p["years_emp"], "requestedLoan": 60000, "tenureMonths": 12},
            "transactions": txns}


def cashflow_features(fi: dict) -> dict:
    t = pd.DataFrame(fi["transactions"]); t["valueDate"] = pd.to_datetime(t.valueDate)
    t["month"] = t.valueDate.dt.to_period("M")
    cr, dr = t[t.type == "CREDIT"], t[t.type == "DEBIT"]
    inflow = cr.groupby("month").amount.sum().reindex(t.month.unique(), fill_value=0)
    emi = dr[dr.narration.str.contains("NACH/EMI")]
    bounces = dr[dr.narration.str.contains("BOUNCE")]
    n_emi_due = len(emi) + len(bounces)
    recent3 = t.month.max() - 2
    return {
        "avg_monthly_inflow_inr": round(float(inflow.mean()), 0),
        "inflow_volatility_cv": round(float(inflow.std() / inflow.mean()), 3) if inflow.mean() else None,
        "months_with_no_income": int((inflow == 0).sum()),
        "avg_monthly_emi_inr": round(float(emi.amount.sum() / t.month.nunique()), 0),
        "emi_bounce_rate": round(len(bounces) / n_emi_due, 3) if n_emi_due else None,
        "emi_bounces_last_3m": int((bounces.month >= recent3).sum()),
        "upi_txn_per_month": round(float((t["mode"] == "UPI").sum() / t.month.nunique()), 1),
        "debit_to_credit_ratio": round(float(dr.amount.sum() / cr.amount.sum()), 3),
        "min_balance_inr": round(float(t.currentBalance.min()), 0),
        "n_emis_on_record": n_emi_due,
    }


def to_model_features(fi: dict, cf: dict) -> dict:
    """Map AA cash-flow signals onto the model's ratio/behaviour inputs. Everything else stays missing
    (the model was trained with missing values and handles them natively)."""
    pr = fi["profile"]; income = cf["avg_monthly_inflow_inr"] or np.nan
    r = 0.24 / 12; n = pr["tenureMonths"]; loan = pr["requestedLoan"]
    new_emi = loan * r / (1 - (1 + r) ** -n)
    bounce = cf["emi_bounce_rate"]
    return {
        "app_age_years": pr["age"], "app_years_employed": pr["yearsEmployed"],
        "app_annuity_to_income": (new_emi + cf["avg_monthly_emi_inr"]) / income,  # FOIR incl. new loan
        "app_credit_to_income": loan / (income * 12),
        "app_credit_term": loan / new_emi,
        "inst_count": cf["n_emis_on_record"],
        "inst_late_rate": bounce, "inst_late_rate_12m": bounce,
        "inst_underpaid_rate": bounce, "inst_underpaid_rate_12m": bounce,
        "inst_mean_pay_ratio": None if bounce is None else 1 - bounce,
    }


def policy_overlay(cf: dict) -> list:
    """Hard rules (illustrative thresholds, set by a credit-policy team, not learned)."""
    hits = []
    if cf["emi_bounces_last_3m"] >= 2: hits.append("2+ EMI bounces in last 3 months")
    if cf["months_with_no_income"] >= 2: hits.append("2+ months with no income credit")
    if cf["avg_monthly_inflow_inr"] < 15000: hits.append("Average monthly inflow below ₹15,000")
    return hits
