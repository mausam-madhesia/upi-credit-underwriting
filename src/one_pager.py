from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "docs"
ss = getSampleStyleSheet(); b = ParagraphStyle("b", parent=ss["BodyText"], fontSize=8.6, leading=11)
h = ParagraphStyle("h", parent=ss["Heading3"], fontSize=10, spaceBefore=4, spaceAfter=2)
doc = SimpleDocTemplate(str(D / "one_pager.pdf"), pagesize=A4, leftMargin=1.4*cm, rightMargin=1.4*cm, topMargin=1.1*cm, bottomMargin=1*cm)
s = [Paragraph("UPI Credit Underwriting Engine — Mausam Madhesia", ss["Title"]),
     Paragraph("github.com/mausam-madhesia/upi-credit-underwriting · Model trained on real Home Credit data (307,511 loans, 8.07% default). "
               "UPI/Account Aggregator data is synthetic. “Kredo” is a fictional lender.", b),
     Paragraph("Problem", h),
     Paragraph("Credit Line on UPI and Account Aggregator data target borrowers with no bureau history. How much does repayment and cash-flow "
               "behaviour add for them, and can decisions stay explainable and fair?", b),
     Paragraph("Approach", h),
     Paragraph("69 features from 7 tables → WoE logistic scorecard (bank baseline) vs LightGBM, with feature-group ablation; stratified 70/15/15 split, "
               "all results on 46,127 held-out applicants. SHAP reason codes, risk-appetite cut-off, expected loss (LGD 45% assumed), fairness audit, "
               "synthetic AA/UPI module + policy rules, Streamlit console.", b),
     Paragraph("Results", h)]
t = Table([["", "AUC", "Gini", "KS", "AUC new-to-credit"],
           ["WoE scorecard", "0.769", "0.538", "0.408", "0.759"],
           ["LightGBM app only", "0.768", "0.536", "0.402", "0.754"],
           ["LightGBM + bureau", "0.773", "0.547", "0.409", "0.754"],
           ["LightGBM + repayment (full)", "0.787", "0.574", "0.437", "0.785"]], colWidths=[5.5*cm, 2*cm, 2*cm, 2*cm, 3.5*cm])
t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef9")),
                       ("FONTNAME", (0, 4), (-1, 4), "Helvetica-Bold"), ("GRID", (0, 0), (-1, -1), .3, colors.grey)]))
s += [t, Spacer(1, 4),
      Paragraph("• New-to-credit: bureau adds nothing; repayment behaviour adds <b>+0.031 AUC</b> (95% CI 0.019–0.043).<br/>"
                "• At a 5% bad-rate ceiling LightGBM approves <b>85%</b> vs 80% for the scorecard (PD cut-off 0.147; EL 2.09% of book).<br/>"
                "• Calibrated: safest decile defaults 0.74%, riskiest 30.1%.<br/>"
                "• Fairness: gender approval ratio 0.92; age 0.745 — removing age made it <b>worse</b> (0.708) via proxies.<br/>"
                "• Synthetic stressed borrower passes the model (PD 12.4%) but is declined by the 2-bounces-in-3-months rule.", b),
      Table([[Image(str(D / "01_ablation_auc.png"), 9*cm, 4.6*cm), Image(str(D / "02_approval_vs_bad_rate.png"), 9*cm, 4.6*cm)]]),
      Table([[Image(str(D / "04_shap_importance.png"), 9*cm, 5.3*cm), Image(str(D / "05_fairness_age.png"), 9*cm, 4.4*cm)]]),
      Paragraph("Limitations", h),
      Paragraph("No out-of-time test (dataset has no dates); not Indian data; external scores dominate; thin-file slice small (358); "
                "LGD/EAD assumed; model never trained on UPI data. v2: out-of-time + PSI monitoring, reject inference, monotonic constraints, "
                "profit-based cut-off, retrain on consented AA data.", b)]
doc.build(s); print("ok")
