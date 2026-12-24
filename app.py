"""Part 5: Churn Radar - a Streamlit dashboard that shows who will leave, why, and what to do.

Run:  streamlit run app.py
"""
import json
import os

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from explain import ACTIONS, driver_shap, explain_customer, shap_values
from prepare_data import split, to_model_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_COLUMNS = [
    "account_id", "industry", "plan", "billing_cycle", "mrr_usd", "discount_pct", "tenure_months",
    "seats_purchased", "seats_active", "logins_per_user_30d", "usage_trend_pct", "days_since_last_login",
    "core_features_used", "integrations_connected", "support_tickets_90d", "unresolved_tickets", "last_nps",
    "payment_failures_90d", "champion_left", "onboarding_completed", "months_to_renewal",
]
HIGH_RISK = 0.50

st.set_page_config(page_title="Churn Radar", page_icon="📡", layout="wide")


# ---------- loading ----------
@st.cache_resource
def load_model():
    model = xgb.XGBClassifier()
    model.load_model(os.path.join(HERE, "model", "churn_xgb.json"))
    with open(os.path.join(HERE, "model", "metadata.json")) as f:
        meta = json.load(f)
    return model, meta


@st.cache_data
def sample_customers() -> pd.DataFrame:
    """The 1,200 test customers the model never saw while learning."""
    raw = pd.read_csv(os.path.join(HERE, "data", "saas_accounts.csv"))
    _, _, test = split(raw)
    return test.drop(columns=["churned"]).reset_index(drop=True)


def score(df: pd.DataFrame, model, cols) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = to_model_matrix(df, cols)
    out = df.copy()
    out["risk"] = model.predict_proba(X)[:, 1]
    out["money_at_risk"] = out.risk * out.mrr_usd
    drivers = driver_shap(shap_values(model, X))
    top_reason, top_action = [], []
    for i in out.index:
        reasons, _ = explain_customer(out.loc[i], drivers.loc[i], top=1)
        top_reason.append(reasons[0]["reason"] if reasons else "No strong risk signal")
        top_action.append(reasons[0]["action"] if reasons else "Keep the usual check-ins")
    out["top_reason"], out["suggested_action"] = top_reason, top_action
    return out, drivers


def risk_label(p: float) -> str:
    return "High" if p >= HIGH_RISK else "Medium" if p >= 0.25 else "Low"


def template_email(row: pd.Series, reasons: list[dict]) -> str:
    """A ready-to-edit retention email built from the customer's own reasons. Needs no API key."""
    lines = {
        "Seat usage": "I noticed only part of your team is using the workspace. I'd love to run a free 30-minute session to get everyone set up.",
        "Usage trend": "Your team's activity has dipped over the last few weeks, and I wanted to check whether anything changed on your side.",
        "Inactivity": "It's been a little while since anyone on your team logged in, so here is one quick win you can try in five minutes.",
        "Integrations": "Most teams like yours get the most value once their main tools are connected. I can set that up with you on a short call.",
        "Feature adoption": "There are two features similar teams rely on that you haven't tried yet. I can show you both in 15 minutes.",
        "Support issues": "I see you still have open support tickets. I've asked a senior engineer to own them and will confirm a fix date this week.",
        "Satisfaction": "I'd really like to hear what would make the product a 9 out of 10 for you.",
        "Payment failures": "Your last payment didn't go through. You can update the card here so nothing gets interrupted: [link to billing page]",
        "Champion left": "I'd love to introduce myself and make sure you have everything you need from us.",
        "Onboarding": "A few onboarding steps are still open, and I can walk you through them in one guided call.",
        "Customer age": "Since you're just getting started, I'll send a few short tips and check in with you in two weeks.",
        "Renewal timing": "Your renewal is coming up, so I've put together a short summary of what your team achieved this year.",
        "Plan and price": "I want to make sure your plan matches how you actually use the product, even if that means a smaller plan.",
        "Industry": "I've attached a short case study from a company in your space.",
    }
    body = "\n\n".join(lines[r["driver"]] for r in reasons[:2]) or "I wanted to check in and see how things are going."
    return (f"Subject: Quick check-in on your account\n\nHi there,\n\n{body}\n\n"
            "Would 20 minutes this week work for a quick call?\n\nBest,\n[Your name]\nCustomer Success")


def claude_email(row: pd.Series, reasons: list[dict], api_key: str) -> str:
    """Optional: let Claude write the email. Uses the visitor's own API key; falls back to the template."""
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    facts = "\n".join(f"- {r['reason']} (suggested action: {r['action']})" for r in reasons)
    prompt = (
        "Write a short, warm customer-success email (under 120 words, plain text, with a subject line) "
        f"to a {row.industry} customer on the {row.plan} plan who may cancel. Address the top issues "
        "below without sounding alarming or mentioning any prediction or risk score, and end with one "
        f"clear ask for a short call. Sign off as [Your name].\n\nIssues:\n{facts}"
    )
    response = client.beta.messages.create(
        model="claude-opus-5-6",
        max_tokens=1000,
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        return template_email(row, reasons)
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    return text or template_email(row, reasons)


# ---------- sidebar ----------
model, meta = load_model()
cols = meta["feature_columns"]

st.sidebar.title("📡 Churn Radar")
st.sidebar.caption("Find the customers who are about to cancel, see why, and act before they leave.")
upload = st.sidebar.file_uploader("Upload your customers (CSV)", type="csv")
st.sidebar.download_button("Download CSV template", pd.DataFrame(columns=RAW_COLUMNS).to_csv(index=False),
                           "churn_radar_template.csv", "text/csv")
capacity = st.sidebar.slider("How many customers can your team contact this week?", 5, 100, 25, 5)


def owner_key() -> str:
    """The owner's own key, only on their machine: .streamlit/secrets.toml or the ANTHROPIC_API_KEY env var.
    Both stay out of GitHub (.gitignore), so the public demo has no key and nobody spends your money."""
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY", "")
    except Exception:  # no secrets file at all
        key = ""
    return key or os.environ.get("ANTHROPIC_API_KEY", "")


api_key = owner_key()
if api_key:
    st.sidebar.success("AI-written emails are on (your own key).")
else:  # visitors may paste their own key; it is never stored
    api_key = st.sidebar.text_input("Anthropic API key (optional, for AI-written emails)", type="password")
st.sidebar.caption("Demo data is synthetic: 8,000 made-up SaaS accounts. No real customer data.")

if upload is not None:
    data = pd.read_csv(upload)
    missing = [c for c in RAW_COLUMNS if c not in data.columns]
    if missing:
        st.error(f"Your file is missing these columns: {', '.join(missing)}. Download the template to see the format.")
        st.stop()
    data = data[RAW_COLUMNS].reset_index(drop=True)
    source = f"your file ({len(data):,} customers)"
else:
    data = sample_customers()
    source = f"demo data ({len(data):,} synthetic customers the model never saw in training)"

scored, drivers = score(data, model, cols)
scored["risk_band"] = scored.risk.map(risk_label)

st.title("Churn Radar")
st.caption(f"Showing {source}. Risk = chance the customer cancels in the next 90 days.")

tab_overview, tab_list, tab_customer, tab_model = st.tabs(
    ["Overview", "This week's save list", "Customer deep-dive", "How good is the model?"])

# ---------- overview ----------
with tab_overview:
    high = scored[scored.risk >= HIGH_RISK]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(scored):,}")
    c2.metric("High risk (50%+)", f"{len(high):,}")
    c3.metric("Monthly revenue at risk", f"${scored.money_at_risk.sum():,.0f}")
    c4.metric("Expected cancellations", f"{scored.risk.sum():,.0f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Why customers are at risk")
        st.caption("Average push towards cancelling, across all customers")
        ups = drivers.clip(lower=0).mean().sort_values(ascending=True).tail(8)
        st.bar_chart(ups.rename("push"), horizontal=True)
    with right:
        st.subheader("Revenue at risk by plan")
        by_plan = scored.groupby("plan")[["money_at_risk"]].sum().sort_values("money_at_risk")
        st.bar_chart(by_plan, horizontal=True)
        st.subheader("Customers by risk")
        st.bar_chart(scored.risk_band.value_counts().reindex(["Low", "Medium", "High"]))

# ---------- save list ----------
with tab_list:
    ranked = scored.sort_values("money_at_risk", ascending=False).reset_index(drop=True)
    picked = ranked.head(capacity)
    share = picked.money_at_risk.sum() / ranked.money_at_risk.sum()
    st.subheader(f"Contact these {capacity} customers first")
    st.write(f"They hold **${picked.money_at_risk.sum():,.0f}** of monthly revenue at risk, "
             f"**{share:.0%}** of the total. Ranked by money at risk (chance of leaving x monthly fee).")
    view = picked[["account_id", "plan", "mrr_usd", "risk", "money_at_risk", "top_reason", "suggested_action"]]
    st.dataframe(
        view, hide_index=True, width="stretch",
        column_config={
            "account_id": "Account", "plan": "Plan",
            "mrr_usd": st.column_config.NumberColumn("Monthly fee", format="$%d"),
            "risk": st.column_config.ProgressColumn("Risk", format="percent", min_value=0, max_value=1),
            "money_at_risk": st.column_config.NumberColumn("Money at risk", format="$%d"),
            "top_reason": "Main reason", "suggested_action": "Suggested action",
        })
    st.download_button("Download this list (CSV)", view.to_csv(index=False), "save_list.csv", "text/csv")

# ---------- customer deep-dive ----------
with tab_customer:
    order = scored.sort_values("money_at_risk", ascending=False).account_id.tolist()
    acc = st.selectbox("Pick a customer", order, index=0)
    i = scored.index[scored.account_id == acc][0]
    row = scored.loc[i]
    reasons, protectors = explain_customer(row, drivers.loc[i])

    c1, c2, c3 = st.columns(3)
    c1.metric("Chance of cancelling", f"{row.risk:.0%}", risk_label(row.risk), delta_color="off")
    c2.metric("Monthly fee", f"${row.mrr_usd:,.0f}")
    c3.metric("Money at risk", f"${row.money_at_risk:,.0f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Why they might leave")
        for r in reasons:
            st.error(f"**{r['reason']}**\n\nAction: {r['action']}")
        if not reasons:
            st.success("No strong warning signs.")
        st.subheader("What keeps them")
        for r in protectors:
            st.success(r["reason"])

    with right:
        st.subheader("What if we fix it?")
        st.caption("Move the sliders to see how the risk changes if your team acts.")
        what = row[RAW_COLUMNS].copy()
        what["seats_active"] = st.slider("Active seats", 1, int(row.seats_purchased), int(row.seats_active))
        what["integrations_connected"] = st.slider("Integrations connected", 0, 6, int(row.integrations_connected))
        what["payment_failures_90d"] = st.slider("Failed payments (90 days)", 0, 3, int(row.payment_failures_90d))
        what["unresolved_tickets"] = st.slider("Open support tickets", 0, int(max(row.support_tickets_90d, 1)),
                                               int(row.unresolved_tickets))
        what["usage_trend_pct"] = st.slider("Usage change, last 30 days (%)", -80, 60, int(row.usage_trend_pct))
        what["onboarding_completed"] = int(st.checkbox("Onboarding finished", bool(row.onboarding_completed)))
        new_risk = float(model.predict_proba(to_model_matrix(pd.DataFrame([what]), cols))[:, 1][0])
        st.metric("Risk after these changes", f"{new_risk:.0%}", f"{(new_risk - row.risk) * 100:+.0f} points",
                  delta_color="inverse")

    st.subheader("Retention email")
    if st.button("Write with Claude" if api_key else "Draft email"):
        try:
            st.session_state["email"] = claude_email(row, reasons, api_key) if api_key else template_email(row, reasons)
        except Exception as err:  # bad key, no network: still give a usable draft
            st.warning(f"AI writing didn't work ({type(err).__name__}), so here is the template version.")
            st.session_state["email"] = template_email(row, reasons)
    st.text_area("Edit before sending", st.session_state.get("email", template_email(row, reasons)), height=260)

# ---------- model card ----------
with tab_model:
    st.subheader("Honest scorecard on 1,200 unseen test customers")
    res = pd.DataFrame(meta["results"]).set_index("model")
    res.columns = ["ROC AUC", "PR AUC", "Hit rate, top 10%", "Leavers caught, top 10%", "Better than random",
                   "Lost revenue caught, top 20%"]
    st.dataframe(res, width="stretch")
    x = res.loc["XGBoost"]
    st.markdown(f"""
- If the team calls the riskiest 10% of customers, **{x['Hit rate, top 10%']:.0%}** of them were really about to leave, about **{x['Better than random']:.1f}x** better than random calls.
- **Why not accuracy?** {meta['test_churn_rate']:.0%} of customers leave, so a lazy model that says "nobody leaves" is already {meta['lazy_accuracy']:.0%} accurate and saves no one.
- **Fair comparison:** XGBoost is compared with logistic regression and a random forest on the same locked test set. On one score (lost revenue caught) logistic regression is slightly ahead.
- **Explanations:** per-customer reasons are SHAP values (TreeSHAP) grouped into plain-English drivers.
- **Data:** synthetic, generated by `generate_data.py` with realistic patterns (cliffs such as seat use under 35% or 2+ failed payments). Real company data will give different numbers; retrain on it before use.
""")
