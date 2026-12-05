import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from decision import REASONS

ROOT = Path(__file__).resolve().parents[1]
R, D = ROOT / "results", ROOT / "docs"; D.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 140})
BLUE, GREY, ORANGE = "#2a6fdb", "#9aa3ad", "#e8772e"
m = json.load(open(R / "metrics.json"))["models"]

# 1 ablation
names = ["WoE logistic scorecard", "LightGBM — application only", "LightGBM — + bureau", "LightGBM — + repayment behaviour (full)"]
labels = ["Scorecard\n(all features)", "LGBM\napp only", "LGBM\n+ bureau", "LGBM\n+ repayment"]
fig, ax = plt.subplots(figsize=(7, 3.6)); w = 0.38
xs = range(len(names))
ax.bar([x - w/2 for x in xs], [m[n]["all"]["auc"] for n in names], w, color=GREY, label="All applicants")
ax.bar([x + w/2 for x in xs], [m[n]["new_to_credit"]["auc"] for n in names], w, color=BLUE, label="New-to-credit (no bureau record)")
for x, n in zip(xs, names):
    ax.text(x - w/2, m[n]["all"]["auc"] + .002, f'{m[n]["all"]["auc"]:.3f}', ha="center", fontsize=8)
    ax.text(x + w/2, m[n]["new_to_credit"]["auc"] + .002, f'{m[n]["new_to_credit"]["auc"]:.3f}', ha="center", fontsize=8)
ax.set_xticks(list(xs)); ax.set_xticklabels(labels); ax.set_ylim(0.72, 0.80); ax.set_ylabel("Test AUC")
ax.set_title("Repayment-behaviour data is what lifts new-to-credit accuracy"); ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(D / "01_ablation_auc.png"); plt.close()

# 2 approval vs bad rate
cl, cs = pd.read_csv(R / "approval_curve_lgbm.csv"), pd.read_csv(R / "approval_curve_scorecard.csv")
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(cs.approval_rate * 100, cs.bad_rate_approved * 100, color=GREY, marker="o", ms=3, label="Scorecard")
ax.plot(cl.approval_rate * 100, cl.bad_rate_approved * 100, color=BLUE, marker="o", ms=3, label="LightGBM")
ax.axhline(5, color=ORANGE, ls="--", lw=1); ax.text(31, 5.15, "risk appetite: 5% bad rate", color=ORANGE, fontsize=8)
ax.set_xlabel("Approval rate (%)"); ax.set_ylabel("Default rate among approved (%)")
ax.set_title("Approval rate vs default rate (test set, 46,127 applicants)"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(D / "02_approval_vs_bad_rate.png"); plt.close()

# 3 calibration by decile
d = pd.read_csv(R / "decile_table.csv")
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.bar(d.decile - .2, d.mean_pd * 100, .4, color=GREY, label="Predicted PD")
ax.bar(d.decile + .2, d.actual_bad_rate * 100, .4, color=BLUE, label="Actual default rate")
ax.set_xticks(d.decile); ax.set_xlabel("Risk decile (1 = safest)"); ax.set_ylabel("%")
ax.set_title("Calibration: predicted vs actual default by decile"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(D / "03_calibration_deciles.png"); plt.close()

# 4 shap
s = pd.read_csv(R / "shap_importance.csv", index_col=0).iloc[:15][::-1]
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.barh(list(s.index), s.mean_abs_shap, color=BLUE)
ax.set_xlabel("Mean |SHAP| (log-odds)"); ax.set_title("What drives the model (top 15 features)")
fig.tight_layout(); fig.savefig(D / "04_shap_importance.png"); plt.close()

# 5 fairness
f = pd.read_csv(R / "fairness.csv"); f = f[f.attribute == "age_band"]
na = json.load(open(R / "fairness_ablation_no_age.json"))
fig, ax = plt.subplots(figsize=(7, 3.4)); x = range(len(f))
ax.bar([i - .2 for i in x], f.approval_rate_among_good_payers * 100, .4, color=BLUE, label="Model with age")
ax.bar([i + .2 for i in x], [na["approval_among_good_by_age_band"][g] * 100 for g in f.group], .4, color=GREY, label="Age removed")
ax.set_xticks(list(x)); ax.set_xticklabels(f.group); ax.set_ylim(60, 100)
ax.set_xlabel("Age band"); ax.set_ylabel("% of good payers approved")
ax.set_title("Removing age does not close the age gap (proxies carry it)"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(D / "05_fairness_age.png"); plt.close()
print("charts done")
