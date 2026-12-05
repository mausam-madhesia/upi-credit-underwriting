"""Build one row per applicant from the Home Credit Default Risk tables.

Input: data/raw/*.csv (Home Credit, Kaggle — real anonymised lending data; never committed).
Output: data/processed/features.parquet

Feature groups (kept deliberately interpretable so every one can be explained in an interview):
  app_*   application form: income, loan size, ratios, employment, age, external scores
  bur_*   credit bureau history (absent => applicant is "new-to-credit" / thin-file)
  prev_*  previous applications with Home Credit (approved/refused history)
  inst_*  installment repayment behaviour (days late, under-payment)  <- closest analogue
          to the repayment / cash-flow signals a UPI or Account Aggregator feed gives
  pos_*, cc_*  monthly balances of POS loans and credit cards
"""
import numpy as np
import pandas as pd
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT = Path(__file__).resolve().parents[1] / "data" / "processed"


def _read(name, cols=None):
    df = pd.read_csv(RAW / f"{name}.csv", usecols=cols)
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    return df


def application():
    a = _read("application_train")
    a["DAYS_EMPLOYED"] = a["DAYS_EMPLOYED"].replace(365243, np.nan)  # sentinel for "not employed / pensioner"
    f = pd.DataFrame({"SK_ID_CURR": a.SK_ID_CURR, "TARGET": a.TARGET})
    f["app_age_years"] = -a.DAYS_BIRTH / 365.25
    f["app_years_employed"] = -a.DAYS_EMPLOYED / 365.25
    f["app_income"] = a.AMT_INCOME_TOTAL
    f["app_credit"] = a.AMT_CREDIT
    f["app_annuity"] = a.AMT_ANNUITY
    f["app_goods_price"] = a.AMT_GOODS_PRICE
    f["app_credit_to_income"] = a.AMT_CREDIT / a.AMT_INCOME_TOTAL
    f["app_annuity_to_income"] = a.AMT_ANNUITY / a.AMT_INCOME_TOTAL  # EMI burden (FOIR-like)
    f["app_credit_term"] = a.AMT_CREDIT / a.AMT_ANNUITY
    f["app_ltv"] = a.AMT_CREDIT / a.AMT_GOODS_PRICE
    f["app_ext1"], f["app_ext2"], f["app_ext3"] = a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3
    f["app_ext_mean"] = a[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)
    f["app_children"] = a.CNT_CHILDREN
    f["app_fam_members"] = a.CNT_FAM_MEMBERS
    f["app_region_rating"] = a.REGION_RATING_CLIENT_W_CITY
    f["app_region_pop"] = a.REGION_POPULATION_RELATIVE
    f["app_days_id_publish"] = -a.DAYS_ID_PUBLISH
    f["app_days_registration"] = -a.DAYS_REGISTRATION
    f["app_days_phone_change"] = -a.DAYS_LAST_PHONE_CHANGE
    f["app_own_car"] = (a.FLAG_OWN_CAR == "Y").astype("int8")
    f["app_own_realty"] = (a.FLAG_OWN_REALTY == "Y").astype("int8")
    f["app_docs_count"] = a.filter(like="FLAG_DOCUMENT_").sum(axis=1)
    f["app_bureau_enquiries_year"] = a.AMT_REQ_CREDIT_BUREAU_YEAR
    f["app_social_def_30"] = a.DEF_30_CNT_SOCIAL_CIRCLE
    for c in ["NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
              "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE"]:
        f["app_" + c.lower()] = a[c].fillna("NA").astype("category")
    # Protected attributes: kept OUT of the model, used only for the fairness audit.
    prot = pd.DataFrame({"SK_ID_CURR": a.SK_ID_CURR, "gender": a.CODE_GENDER,
                         "age_years": f.app_age_years})
    return f, prot


def bureau():
    b = _read("bureau")
    b["active"] = (b.CREDIT_ACTIVE == "Active").astype("int8")
    b["overdue"] = (b.CREDIT_DAY_OVERDUE > 0).astype("int8")
    b["debt_ratio"] = b.AMT_CREDIT_SUM_DEBT / b.AMT_CREDIT_SUM.replace(0, np.nan)
    g = b.groupby("SK_ID_CURR")
    f = pd.DataFrame({
        "bur_count": g.size(),
        "bur_active_count": g.active.sum(),
        "bur_overdue_count": g.overdue.sum(),
        "bur_max_overdue_days": g.CREDIT_DAY_OVERDUE.max(),
        "bur_total_debt": g.AMT_CREDIT_SUM_DEBT.sum(),
        "bur_total_credit": g.AMT_CREDIT_SUM.sum(),
        "bur_mean_debt_ratio": g.debt_ratio.mean(),
        "bur_days_since_last": -g.DAYS_CREDIT.max(),
        "bur_days_since_first": -g.DAYS_CREDIT.min(),
        "bur_prolong_count": g.CNT_CREDIT_PROLONG.sum(),
        "bur_max_overdue_amt": g.AMT_CREDIT_MAX_OVERDUE.max(),
    })
    return f.reset_index()


def previous():
    p = _read("previous_application", ["SK_ID_CURR", "NAME_CONTRACT_STATUS", "AMT_APPLICATION",
                                        "AMT_CREDIT", "DAYS_DECISION", "CNT_PAYMENT"])
    p["approved"] = (p.NAME_CONTRACT_STATUS == "Approved").astype("int8")
    p["refused"] = (p.NAME_CONTRACT_STATUS == "Refused").astype("int8")
    p["ask_vs_got"] = p.AMT_CREDIT / p.AMT_APPLICATION.replace(0, np.nan)
    g = p.groupby("SK_ID_CURR")
    return pd.DataFrame({
        "prev_count": g.size(),
        "prev_approved_rate": g.approved.mean(),
        "prev_refused_count": g.refused.sum(),
        "prev_mean_ask_vs_got": g.ask_vs_got.mean(),
        "prev_days_since_last": -g.DAYS_DECISION.max(),
        "prev_mean_term": g.CNT_PAYMENT.mean(),
    }).reset_index()


def installments():
    i = _read("installments_payments")
    i["days_late"] = (i.DAYS_ENTRY_PAYMENT - i.DAYS_INSTALMENT).clip(lower=0)
    i["late"] = (i.days_late > 0).astype("int8")
    i["late30"] = (i.days_late > 30).astype("int8")
    i["underpaid"] = (i.AMT_PAYMENT < i.AMT_INSTALMENT * 0.99).astype("int8")
    i["pay_ratio"] = i.AMT_PAYMENT / i.AMT_INSTALMENT.replace(0, np.nan)
    recent = i[i.DAYS_INSTALMENT >= -365]
    g, gr = i.groupby("SK_ID_CURR"), recent.groupby("SK_ID_CURR")
    f = pd.DataFrame({
        "inst_count": g.size(),
        "inst_late_rate": g.late.mean(),
        "inst_late30_rate": g.late30.mean(),
        "inst_max_days_late": g.days_late.max(),
        "inst_mean_days_late": g.days_late.mean(),
        "inst_underpaid_rate": g.underpaid.mean(),
        "inst_mean_pay_ratio": g.pay_ratio.mean(),
        "inst_total_paid": g.AMT_PAYMENT.sum(),
    })
    f["inst_late_rate_12m"] = gr.late.mean()
    f["inst_underpaid_rate_12m"] = gr.underpaid.mean()
    return f.reset_index()


def pos():
    p = _read("POS_CASH_balance", ["SK_ID_CURR", "SK_DPD", "SK_DPD_DEF", "CNT_INSTALMENT_FUTURE"])
    g = p.groupby("SK_ID_CURR")
    return pd.DataFrame({
        "pos_months": g.size(),
        "pos_max_dpd": g.SK_DPD.max(),
        "pos_dpd_def_rate": (p.SK_DPD_DEF > 0).groupby(p.SK_ID_CURR).mean(),
        "pos_mean_future_inst": g.CNT_INSTALMENT_FUTURE.mean(),
    }).reset_index()


def credit_card():
    c = _read("credit_card_balance", ["SK_ID_CURR", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL",
                                       "AMT_DRAWINGS_ATM_CURRENT", "AMT_PAYMENT_CURRENT",
                                       "AMT_INST_MIN_REGULARITY", "SK_DPD"])
    c["util"] = c.AMT_BALANCE / c.AMT_CREDIT_LIMIT_ACTUAL.replace(0, np.nan)
    c["paid_below_min"] = (c.AMT_PAYMENT_CURRENT < c.AMT_INST_MIN_REGULARITY).astype("int8")
    g = c.groupby("SK_ID_CURR")
    return pd.DataFrame({
        "cc_mean_util": g.util.mean(),
        "cc_max_util": g.util.max(),
        "cc_mean_atm_draw": g.AMT_DRAWINGS_ATM_CURRENT.mean(),
        "cc_paid_below_min_rate": g.paid_below_min.mean(),
        "cc_max_dpd": g.SK_DPD.max(),
    }).reset_index()


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    f, prot = application()
    for fn in (bureau, previous, installments, pos, credit_card):
        part = fn()
        f = f.merge(part, on="SK_ID_CURR", how="left")
        print(fn.__name__, part.shape)
    f["new_to_credit"] = f.bur_count.isna().astype("int8")  # no record at the credit bureau
    f.to_parquet(OUT / "features.parquet")
    prot.to_parquet(OUT / "protected.parquet")
    print("features", f.shape, "default rate", round(f.TARGET.mean(), 4),
          "new-to-credit share", round(f.new_to_credit.mean(), 4))


if __name__ == "__main__":
    build()
