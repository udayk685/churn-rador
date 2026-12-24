"""Part 4: for each customer, say WHY the model thinks they will leave and WHAT to do about it.

Uses SHAP values (TreeSHAP), computed by XGBoost itself with pred_contribs=True.
Each SHAP value is how much one column pushed this customer's risk up (+) or down (-).
"""
import numpy as np
import pandas as pd
import xgboost as xgb

# Many columns tell one story, so we add their pushes together into one "driver".
DRIVERS = {
    "Seat usage": ["seat_utilization", "seats_active", "seats_purchased"],
    "Usage trend": ["usage_trend_pct", "logins_per_user_30d"],
    "Inactivity": ["days_since_last_login"],
    "Integrations": ["integrations_connected"],
    "Feature adoption": ["core_features_used"],
    "Support issues": ["support_tickets_90d", "unresolved_tickets", "unresolved_ratio"],
    "Satisfaction": ["last_nps", "nps_missing"],
    "Payment failures": ["payment_failures_90d"],
    "Champion left": ["champion_left"],
    "Onboarding": ["onboarding_completed"],
    "Customer age": ["tenure_months"],
    "Renewal timing": ["months_to_renewal", "renewal_soon", "billing_cycle_Annual", "billing_cycle_Monthly"],
    "Plan and price": ["plan_Starter", "plan_Growth", "plan_Enterprise", "mrr_usd", "discount_pct"],
}
DRIVERS["Industry"] = []  # filled with the industry_* columns at run time

ACTIONS = {
    "Seat usage": "Run a 30-minute re-onboarding session for inactive users, or offer to right-size seats before renewal.",
    "Usage trend": "Customer success check-in this week: share a usage report and ask what changed.",
    "Inactivity": "Send a re-engagement email with one quick win, then call the admin if there is no login in 3 days.",
    "Integrations": "Offer a free setup call to connect their main tool (Slack, CRM, Google Drive).",
    "Feature adoption": "Trigger an in-app guide for the 2 features similar customers use most.",
    "Support issues": "Escalate open tickets to a senior engineer and confirm a fix date with the customer.",
    "Satisfaction": "Personal follow-up on the last survey score: ask what one thing would make it a 9.",
    "Payment failures": "Start a payment-recovery flow: card update email, then a call before the account is suspended.",
    "Champion left": "Find the new decision maker and book an intro call with your account lead.",
    "Onboarding": "Finish onboarding: book a guided setup call and track the remaining steps.",
    "Customer age": "New customer: daily tips for the first 30 days and a 2-week check-in call.",
    "Renewal timing": "Start renewal talks now with a value summary of what they achieved this year.",
    "Plan and price": "Review fit: offer a plan that matches their usage instead of losing them.",
    "Industry": "Share a case study from a similar company.",
}


def driver_columns(columns):
    groups = {k: [c for c in v if c in columns] for k, v in DRIVERS.items()}
    groups["Industry"] = [c for c in columns if c.startswith("industry_")]
    return groups


def shap_values(model: xgb.XGBClassifier, X: pd.DataFrame) -> pd.DataFrame:
    """One SHAP value per customer per column (last column of pred_contribs is the base value)."""
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return pd.DataFrame(contrib[:, :-1], columns=X.columns, index=X.index)


def driver_shap(shap_df: pd.DataFrame) -> pd.DataFrame:
    groups = driver_columns(list(shap_df.columns))
    return pd.DataFrame({d: shap_df[cols].sum(axis=1) for d, cols in groups.items() if cols})


def describe(driver: str, row: pd.Series) -> str:
    """Plain-English reason using this customer's own numbers."""
    r = row
    util = r.seats_active / r.seats_purchased
    texts = {
        "Seat usage": f"Only {int(r.seats_active)} of {int(r.seats_purchased)} seats are used ({util:.0%})",
        "Usage trend": f"Usage changed {r.usage_trend_pct:+.0f}% in the last 30 days",
        "Inactivity": f"No login for {int(r.days_since_last_login)} days",
        "Integrations": f"{int(r.integrations_connected)} integrations connected",
        "Feature adoption": f"Uses {int(r.core_features_used)} of 8 core features",
        "Support issues": f"{int(r.unresolved_tickets)} of {int(r.support_tickets_90d)} support tickets still open",
        "Satisfaction": "Did not answer the last survey" if pd.isna(r.last_nps) else f"Last survey score {r.last_nps:.0f}/10",
        "Payment failures": f"{int(r.payment_failures_90d)} failed payments in 90 days",
        "Champion left": "The person who bought the tool has left" if r.champion_left else "Main contact still there",
        "Onboarding": "Onboarding not finished" if not r.onboarding_completed else "Onboarding finished",
        "Customer age": f"Customer for {int(r.tenure_months)} months",
        "Renewal timing": (f"Annual plan, renewal in {int(r.months_to_renewal)} months"
                           if r.billing_cycle == "Annual" else "Monthly plan, can cancel any month"),
        "Plan and price": f"{r.plan} plan, ${r.mrr_usd:,.0f}/month",
        "Industry": f"{r.industry} company",
    }
    return texts[driver]


def explain_customer(row: pd.Series, drivers_row: pd.Series, top: int = 3):
    """Top reasons that push risk UP, plus things that keep the customer (push risk DOWN)."""
    ups = drivers_row[drivers_row > 0.05].sort_values(ascending=False).head(top)
    downs = drivers_row[drivers_row < -0.05].sort_values().head(2)
    reasons = [{"driver": d, "reason": describe(d, row), "push": round(float(v), 2), "action": ACTIONS[d]}
               for d, v in ups.items()]
    protectors = [{"driver": d, "reason": describe(d, row), "push": round(float(v), 2)} for d, v in downs.items()]
    return reasons, protectors


if __name__ == "__main__":
    import json, os
    from prepare_data import split, to_model_matrix
    here = os.path.dirname(os.path.abspath(__file__))
    meta = json.load(open(os.path.join(here, "model", "metadata.json")))
    model = xgb.XGBClassifier(); model.load_model(os.path.join(here, "model", "churn_xgb.json"))
    raw = pd.read_csv(os.path.join(here, "data", "saas_accounts.csv"))
    _, _, test = split(raw)
    X = to_model_matrix(test, meta["feature_columns"])
    test = test.assign(risk=model.predict_proba(X)[:, 1])
    test["money_at_risk"] = test.risk * test.mrr_usd
    D = driver_shap(shap_values(model, X))

    print("Drivers that matter most across all test customers (mean |push|):")
    print(D.abs().mean().sort_values(ascending=False).round(3).to_string())
    # example: the riskiest customer by money at risk
    for idx in test.sort_values("money_at_risk", ascending=False).index[:2]:
        row = test.loc[idx]
        reasons, keep = explain_customer(row, D.loc[idx])
        print(f"\n{row.account_id}: risk {row.risk:.0%}, ${row.mrr_usd:,.0f}/month, really churned={row.churned}")
        for r in reasons: print("  UP  ", r["reason"], f"({r['push']:+})", "->", r["action"])
        for r in keep: print("  DOWN", r["reason"], f"({r['push']:+})")
