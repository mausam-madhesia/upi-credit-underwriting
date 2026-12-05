"""Kredo Underwriting Console — Streamlit demo.
"Kredo" is a FICTIONAL lender. Model trained on the real Home Credit Default Risk dataset;
all UPI / Account Aggregator data in this app is SYNTHETIC."""
import sys, json
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from decision import Engine, POLICY_CUTOFF  # noqa: E402
from upi_aa import PERSONAS, generate_statement, cashflow_features, to_model_features, policy_overlay  # noqa: E402

st.set_page_config(page_title="Kredo Underwriting Console", layout="wide")
R = ROOT / "results"


@st.cache_resource
def engine():
    return Engine()


st.title("Kredo Underwriting Console")
st.caption("Fictional lender. Model: LightGBM trained on the real Home Credit Default Risk data (307,511 loans). "
           "UPI / Account Aggregator statements in this demo are **synthetic**.")

t1, t2, t3, t4 = st.tabs(["Risk dashboard", "Score a UPI/AA applicant (synthetic)", "Score manually", "Model card"])

with t1:
    cl, cs = pd.read_csv(R / "approval_curve_lgbm.csv"), pd.read_csv(R / "approval_curve_scorecard.csv")
    ar = st.slider("Target approval rate", 0.30, 1.00, 0.85, 0.05)
    row = cl.loc[(cl.approval_rate - ar).abs().idxmin()]; rs = cs.loc[(cs.approval_rate - ar).abs().idxmin()]
    c = st.columns(4)
    c[0].metric("PD cut-off", f"{row.cutoff_pd:.3f}")
    c[1].metric("Default rate among approved", f"{row.bad_rate_approved:.2%}", f"{(row.bad_rate_approved - rs.bad_rate_approved):+.2%} vs scorecard", delta_color="inverse")
    c[2].metric("Expected loss (% of book, LGD 45%)", f"{row.expected_loss_pct_of_book:.2%}")
    c[3].metric("Defaulters declined", f"{row.defaulters_caught_pct:.1%}")
    chart = pd.DataFrame({"LightGBM": cl.set_index("approval_rate").bad_rate_approved,
                          "Scorecard": cs.set_index("approval_rate").bad_rate_approved})
    st.line_chart(chart, x_label="Approval rate", y_label="Default rate among approved")
    st.caption("Test set: 46,127 held-out applicants. LGD = 45% (Basel foundation-IRB unsecured), EAD = loan amount — assumptions.")
    st.image(str(ROOT / "docs" / "03_calibration_deciles.png"))

with t2:
    st.warning("SYNTHETIC DATA — simulated Account Aggregator bank statement, no real person.")
    a, b = st.columns([1, 2])
    persona = a.selectbox("Persona", list(PERSONAS))
    seed = a.number_input("Random seed", 1, 9999, 7)
    fi = generate_statement(persona, seed=int(seed))
    cf = cashflow_features(fi); mf = to_model_features(fi, cf)
    r = engine().score(mf); rules = policy_overlay(cf)
    final = "DECLINE" if rules or r["decision"] == "DECLINE" else "APPROVE"
    a.subheader(f"{'✅' if final == 'APPROVE' else '❌'} {final}")
    a.write(f"Model PD **{r['pd']:.1%}** (cut-off {POLICY_CUTOFF:.1%}) · requested ₹{fi['profile']['requestedLoan']:,} over {fi['profile']['tenureMonths']} months")
    if rules:
        a.error("Policy rules hit: " + "; ".join(rules))
    a.write("**Risk reasons:** " + ", ".join(x["reason"] for x in r["risk_reasons"]) if r["risk_reasons"] else "No risk reasons from supplied data")
    a.write("**Positive factors:** " + ", ".join(x["reason"] for x in r["positive_factors"]))
    a.caption(f"Only {r['fields_supplied']} of 69 model inputs come from the AA feed; the rest are missing "
              f"(their combined effect: {r['missing_data_effect_logodds']:+.2f} log-odds). Reason codes never cite missing data.")
    b.subheader("Cash-flow features (₹)"); b.json(cf)
    tx = pd.DataFrame(fi["transactions"]); tx["valueDate"] = pd.to_datetime(tx.valueDate)
    b.line_chart(tx.set_index("valueDate").currentBalance, y_label="Balance ₹")
    b.dataframe(tx.tail(40), width="stretch", height=250)

with t3:
    st.write("Fill in what you know; anything left blank is treated as missing.")
    c = st.columns(3)
    feats = {
        "app_ext_mean": c[0].slider("Avg external credit score (0–1)", 0.0, 1.0, 0.52),
        "app_age_years": c[0].slider("Age", 21, 69, 35),
        "app_years_employed": c[0].slider("Years employed", 0.0, 40.0, 4.5),
        "app_annuity_to_income": c[1].slider("EMI / income", 0.02, 0.8, 0.16),
        "app_credit_to_income": c[1].slider("Loan / annual income", 0.1, 10.0, 3.3),
        "app_credit_term": c[1].slider("Term (loan / EMI, months)", 6.0, 45.0, 20.0),
        "inst_count": c[2].slider("Past EMIs on record", 0, 200, 25),
        "inst_late_rate_12m": c[2].slider("Share of EMIs late, last 12m", 0.0, 1.0, 0.0),
        "inst_underpaid_rate": c[2].slider("Share of EMIs under-paid", 0.0, 1.0, 0.0),
    }
    r = engine().score(feats)
    st.subheader(f"{'✅' if r['decision'] == 'APPROVE' else '❌'} {r['decision']} — PD {r['pd']:.1%} (cut-off {POLICY_CUTOFF:.1%})")
    st.write("**Risk reasons:**", ", ".join(x["reason"] for x in r["risk_reasons"]) or "none")
    st.write("**Positive factors:**", ", ".join(x["reason"] for x in r["positive_factors"]) or "none")

with t4:
    m = json.load(open(R / "metrics.json"))["models"]
    rows = [{"model": k, "AUC (all)": v["all"]["auc"], "Gini": v["all"]["gini"], "KS": v["all"]["ks"],
             "AUC (new-to-credit)": v["new_to_credit"]["auc"]} for k, v in m.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.image(str(ROOT / "docs" / "01_ablation_auc.png")); st.image(str(ROOT / "docs" / "04_shap_importance.png"))
    st.subheader("Fairness audit (at policy cut-off)")
    st.dataframe(pd.read_csv(R / "fairness.csv"), hide_index=True, width="stretch")
    st.image(str(ROOT / "docs" / "05_fairness_age.png"))
