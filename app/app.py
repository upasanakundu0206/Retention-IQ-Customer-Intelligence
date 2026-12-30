import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from policy import evaluate, expected_value, select

st.set_page_config(page_title="Retention Intelligence | AntBox", page_icon="◈", layout="wide")

# ------------------------- Design system -------------------------
BG = "#F3EEE2"
CARD = "#F9F6EF"
SIDEBAR = "#FBF8F1"
DARK = "#29241F"
TEXT = "#29251F"
MUTED = "#81796D"
ACCENT = "#A58D6D"
BEIGE = "#D8C8AE"
BORDER = "#E6DED1"
GREEN = "#527B5A"
RED = "#B96860"
CHART = "#A9987D"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {{ font-family: Inter, sans-serif; }}
html, body, [class*="css"] {{ font-family: Inter, sans-serif; }}
.stApp {{ background:{BG}; color:{TEXT}; }}
.block-container {{ padding:1.2rem 2rem 2.5rem; max-width:1600px; }}
[data-testid="stSidebar"] {{ background:{SIDEBAR}; border-right:1px solid {BORDER}; }}
[data-testid="stSidebar"] > div {{ padding-top:1.3rem; }}
[data-testid="stSidebarNav"] {{ display:none; }}
h1,h2,h3,h4 {{ color:{TEXT}; letter-spacing:-.035em; }}
p, label, .stCaption {{ color:{MUTED}; }}
.topbar {{ background:{DARK}; color:#F9F6EF; padding:17px 23px; border-radius:13px; margin-bottom:23px; display:flex; justify-content:space-between; align-items:center; }}
.brand {{ font-size:14px; font-weight:800; letter-spacing:1.4px; color:#F9F6EF; }}
.brand-sub {{ font-size:10px; color:#C9BDAA; margin-top:3px; letter-spacing:.5px; }}
.top-status {{ font-size:11px; color:#E6DCCB; text-align:right; }}
.eyebrow {{ color:{ACCENT}; font-size:11px; font-weight:700; letter-spacing:1.5px; text-transform:uppercase; margin-bottom:7px; }}
.page-sub {{ color:{MUTED}; font-size:14px; margin-top:-8px; margin-bottom:20px; }}
.kpi {{ background:{CARD}; border:1px solid {BORDER}; border-radius:14px; padding:17px 19px; min-height:124px; box-shadow:0 3px 12px rgba(55,43,27,.035); }}
.kpi-label {{ color:{MUTED}; font-size:10px; font-weight:700; letter-spacing:1.1px; text-transform:uppercase; }}
.kpi-value {{ color:{TEXT}; font-size:27px; font-weight:750; margin-top:10px; letter-spacing:-1px; }}
.kpi-note {{ color:{MUTED}; font-size:11px; margin-top:4px; }}
.panel {{ background:{CARD}; border:1px solid {BORDER}; border-radius:14px; padding:18px 20px; box-shadow:0 3px 12px rgba(55,43,27,.025); }}
.policy-card {{ background:{CARD}; border:1px solid {BORDER}; border-radius:14px; padding:17px; min-height:200px; }}
.policy-best {{ border:1.5px solid {ACCENT}; box-shadow:0 4px 16px rgba(90,68,39,.08); }}
.small-muted {{ color:{MUTED}; font-size:12px; }}
div[data-testid="stMetric"] {{ background:{CARD}; border:1px solid {BORDER}; border-radius:12px; padding:14px 16px; }}
div[data-testid="stMetricLabel"] p {{ color:{MUTED}; font-size:11px; }}
div[data-testid="stMetricValue"] {{ color:{TEXT}; font-size:25px; }}
.stButton button {{ border-radius:9px; border:1px solid {BEIGE}; color:{TEXT}; background:{CARD}; }}
.stButton button:hover {{ border-color:{ACCENT}; color:{TEXT}; }}
.stTabs [data-baseweb="tab-list"] {{ gap:8px; }}
.stTabs [data-baseweb="tab"] {{ background:{CARD}; border-radius:8px 8px 0 0; }}
hr {{ border-color:{BORDER}; }}
[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:10px; }}
</style>
""", unsafe_allow_html=True)

# ------------------------- Data loading -------------------------
@st.cache_data
def read_csv(relative, **kwargs):
    path = ROOT / relative
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, **kwargs)

pred = read_csv("reports/test_predictions.csv")
monthly = read_csv("reports/monthly_revenue.csv")
quality = read_csv("reports/data_quality.csv")
scores = read_csv("reports/model_scores.csv")
backtest = read_csv("reports/backtest_summary.csv")
transactions = read_csv("data/processed/transactions_clean.csv")

if pred.empty:
    st.error("reports/test_predictions.csv is missing or empty. Run the Part C model pipeline first.")
    st.stop()

required = ["CustomerID", "p_churn", "spend_90", "recency_days", "churn"]
missing = [c for c in required if c not in pred.columns]
if missing:
    st.error(f"Prediction file is missing required columns: {missing}")
    st.stop()

pred["CustomerID"] = pred["CustomerID"].astype(str).str.replace(r"\.0$", "", regex=True)
pred["p_churn"] = pd.to_numeric(pred["p_churn"], errors="coerce")
pred["spend_90"] = pd.to_numeric(pred["spend_90"], errors="coerce").fillna(0)
pred["recency_days"] = pd.to_numeric(pred["recency_days"], errors="coerce")
pred["churn"] = pd.to_numeric(pred["churn"], errors="coerce")
pred = pred.dropna(subset=["CustomerID", "p_churn", "recency_days", "churn"]).copy()
pred["p_churn"] = pred["p_churn"].clip(0, 1)

# Keep the final backtest cutoff for all customer-facing decisions.
cutoff = pd.to_datetime(pred["cutoff"].iloc[0]) if "cutoff" in pred.columns else pd.Timestamp("2011-09-10")
if not transactions.empty:
    transactions["InvoiceDate"] = pd.to_datetime(transactions["InvoiceDate"], errors="coerce")
    transactions["CustomerID"] = transactions["CustomerID"].astype("string").str.replace(r"\.0$", "", regex=True)
    pre_tx = transactions[(transactions["InvoiceDate"] < cutoff) & (~transactions["IsCancel"].astype(bool))].copy()
else:
    pre_tx = pd.DataFrame()

# Pre-cutoff profile only; avoids post-cutoff information leakage.
if not pre_tx.empty:
    profile = pre_tx.groupby("CustomerID").agg(
        historical_spend=("Revenue", "sum"),
        orders=("Invoice", "nunique"),
        units=("Quantity", "sum"),
        last_purchase=("InvoiceDate", "max"),
        country=("Country", lambda x: x.mode().iloc[0] if not x.mode().empty else "Unknown")
    ).reset_index()
    profile["CustomerID"] = profile["CustomerID"].astype(str)
else:
    profile = pd.DataFrame(columns=["CustomerID", "historical_spend", "orders", "units", "last_purchase", "country"])

customers = pred.merge(profile, on="CustomerID", how="left")
customers["country"] = customers["country"].fillna("Not available")
customers["historical_spend"] = customers["historical_spend"].fillna(0)
customers["orders"] = customers["orders"].fillna(customers.get("frequency", 0)).fillna(0)
customers["avg_order_value"] = customers["historical_spend"] / customers["orders"].replace(0, pd.NA)
customers["avg_order_value"] = customers["avg_order_value"].fillna(0)

# ------------------------- Sidebar navigation -------------------------
with st.sidebar:
    st.markdown(f"<div style='padding:8px 7px 20px'><div style='font-size:21px;color:{DARK};font-weight:800;letter-spacing:-.8px'>◈ RETENTION</div><div style='font-size:10px;color:{MUTED};letter-spacing:1.2px'>INTELLIGENCE · ANTBOX</div></div>", unsafe_allow_html=True)
    st.markdown("<div class='eyebrow'>WORKSPACE</div>", unsafe_allow_html=True)
    page = st.radio("Navigation", ["Overview", "Customer Intelligence", "Policy Comparison", "Churn Analytics", "Model Performance", "Data Quality", "Campaign Settings"], label_visibility="collapsed")
    st.divider()
    st.markdown(f"<div style='font-size:11px;color:{MUTED};line-height:1.8'><b style='color:{TEXT}'>PROJECT</b><br>Data Scientist Intern Project<br><br><b style='color:{TEXT}'>DATASET</b><br>UCI Online Retail II<br><br><span style='color:{GREEN}'>● Predictions loaded</span></div>", unsafe_allow_html=True)

# ------------------------- Top navigation -------------------------
st.markdown(f"""<div class='topbar'><div><div class='brand'>ANTBOX&nbsp; / &nbsp;CUSTOMER INTELLIGENCE</div><div class='brand-sub'>Customer Analytics & Revenue Protection Platform</div></div><div class='top-status'>● DATA READY<br><span style='color:#C9BDAA'>Test cutoff · {cutoff:%d %b %Y}</span></div></div>""", unsafe_allow_html=True)

# ------------------------- Campaign controls shared by all pages -------------------------
def campaign_controls():
    with st.expander("Campaign assumptions · adjust to recalculate all policy results", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        budget = c1.slider("Retention budget ($)", 0, 20000, 5000, 500, key="budget")
        cost = c2.slider("Offer cost ($)", 1, 50, 15, key="cost")
        margin = c3.slider("Gross margin (%)", 5, 80, 30, key="margin") / 100
        save_rate = c4.slider("Save rate (%)", 0, 60, 25, key="save_rate") / 100
    return budget, cost, margin, save_rate

budget, cost, margin, save_rate = campaign_controls()
result = evaluate(pred, budget, cost, margin, save_rate)
selected = {key: select(pred, key, budget, cost, margin, save_rate) for key in ["A", "B", "C"]}
result["policy_short"] = ["Heuristic", "Churn-only", "Expected Value"]
best = result.loc[result["net_profit"].idxmax()]
best_name = best["policy"]

# Common plot styling
def style_fig(fig, height=330):
    fig.update_layout(height=height, paper_bgcolor=CARD, plot_bgcolor=CARD, font=dict(family="Inter", color=TEXT, size=11), margin=dict(l=12,r=12,t=28,b=12), legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(showgrid=False, linecolor=BORDER, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=BORDER, zerolinecolor=BORDER, tickfont=dict(color=MUTED))
    return fig

def kpi(label, value, note):
    st.markdown(f"<div class='kpi'><div class='kpi-label'>{label}</div><div class='kpi-value'>{value}</div><div class='kpi-note'>{note}</div></div>", unsafe_allow_html=True)

def section(title, subtitle=None):
    st.markdown(f"<div class='eyebrow'>{title}</div>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<div class='page-sub'>{subtitle}</div>", unsafe_allow_html=True)

# ------------------------- OVERVIEW -------------------------
if page == "Overview":
    section("OVERVIEW · CUSTOMER & REVENUE", "Understand customer behaviour, identify churn risks and protect valuable revenue.")
    st.title("Customer Retention Overview")
    predicted_churners = int((pred["p_churn"] >= 0.5).sum())
    cols = st.columns(4)
    with cols[0]: kpi("TOTAL CUSTOMERS", f"{len(pred):,}", "Out-of-time test population")
    with cols[1]: kpi("PREDICTED CHURNERS", f"{predicted_churners:,}", "Probability ≥ 50%")
    with cols[2]: kpi("EXPECTED NET PROFIT", f"${best['net_profit']:,.0f}", best_name)
    with cols[3]: kpi("CAMPAIGN ROI", f"{best['roi']:.1%}", "Best current policy")
    st.write("")
    left, right = st.columns([1.55, 1])
    with left:
        with st.container(border=True):
            st.subheader("Revenue & Customer Activity")
            if not monthly.empty and {"month", "Revenue"}.issubset(monthly.columns):
                m = monthly.copy(); m["month"] = pd.to_datetime(m["month"], errors="coerce"); m = m.dropna(subset=["month"])
                fig = px.area(m, x="month", y="Revenue", markers=True, color_discrete_sequence=[CHART], labels={"month":"Month", "Revenue":"Revenue (£)"})
                fig.update_traces(line_width=2.5, fillcolor="rgba(169,152,125,.20)", hovertemplate="%{x|%b %Y}<br>Revenue: £%{y:,.0f}<extra></extra>")
                st.plotly_chart(style_fig(fig, 340), use_container_width=True)
            else: st.info("Monthly revenue report is unavailable. Run the cleaning pipeline to generate it.")
    with right:
        with st.container(border=True):
            st.subheader("Churn Risk Mix")
            risk = pd.cut(pred["p_churn"], bins=[-0.001, .3, .6, 1.001], labels=["Low", "Medium", "High"])
            risk_counts = risk.value_counts().reindex(["Low", "Medium", "High"], fill_value=0).rename_axis("Risk").reset_index(name="Customers")
            fig = px.pie(risk_counts, names="Risk", values="Customers", hole=.68, color="Risk", color_discrete_map={"Low":BEIGE,"Medium":ACCENT,"High":RED})
            fig.update_traces(textinfo="percent", hovertemplate="%{label}: %{value:,}<extra></extra>")
            st.plotly_chart(style_fig(fig, 340), use_container_width=True)
    section("RETENTION POLICY PERFORMANCE", "Three targeting strategies evaluated on the same out-of-time test population.")
    cards = st.columns(3)
    for i, r in result.iterrows():
        with cards[i]:
            is_best = r["policy"] == best_name
            st.markdown(f"<div class='policy-card {'policy-best' if is_best else ''}'><div style='font-size:10px;letter-spacing:1px;color:{ACCENT};font-weight:700'>{'BEST PERFORMER' if is_best else 'TARGETING POLICY'}</div><div style='font-size:17px;font-weight:700;margin:8px 0 14px'>{r['policy']}</div><div style='font-size:25px;font-weight:750'>${r['net_profit']:,.2f}</div><div class='small-muted'>Net profit · ROI {r['roi']:.1%}</div><hr style='border-color:{BORDER}'><div class='small-muted'>Targeted <b style='color:{TEXT}'>{int(r['targeted']):,}</b> &nbsp; · &nbsp; True churners <b style='color:{TEXT}'>{int(r['true_churners']):,}</b></div><div class='small-muted' style='margin-top:7px'>Campaign spend <b style='color:{TEXT}'>${r['spent']:,.2f}</b></div></div>", unsafe_allow_html=True)
    st.write("")
    with st.container(border=True):
        st.subheader("Policy Profitability")
        fig = px.bar(result, x="policy_short", y="net_profit", color="net_profit", color_continuous_scale=[RED, "#D9CBB6", ACCENT], labels={"policy_short":"Policy", "net_profit":"Net profit ($)"}, text_auto=".2s")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig, 300), use_container_width=True)

# ------------------------- CUSTOMER INTELLIGENCE -------------------------
elif page == "Customer Intelligence":
    section("CUSTOMER INTELLIGENCE", "Explore customer-level churn risk and retention value using pre-cutoff transaction history.")
    st.title("Customer Intelligence")
    ids = sorted(customers["CustomerID"].unique())
    chosen_id = st.selectbox("Search Customer ID", ids, index=0 if ids else None)
    row = customers[customers["CustomerID"] == chosen_id].iloc[0]
    ev = float(expected_value(pd.DataFrame([row]), cost, margin, save_rate).iloc[0])
    targeted = chosen_id in set(selected["C"]["CustomerID"].astype(str))
    status = "TARGET FOR RETENTION" if targeted and ev > 0 else "SKIP RETENTION OFFER"
    st.markdown(f"<div class='panel'><div class='eyebrow'>CUSTOMER RECOMMENDATION</div><div style='font-size:22px;font-weight:800;color:{GREEN if status.startswith('TARGET') else RED}'>{status}</div><div class='small-muted'>Policy C budget allocation and positive expected-value eligibility are both considered.</div></div>", unsafe_allow_html=True)
    st.write("")
    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("CHURN PROBABILITY", f"{row.p_churn:.1%}", "Model prediction")
    with c2: kpi("EXPECTED NET VALUE", f"${ev:,.2f}", "After offer cost")
    with c3: kpi("LAST 90-DAY SPEND", f"£{row.spend_90:,.2f}", "Expected spend proxy")
    with c4: kpi("DAYS SINCE PURCHASE", f"{int(row.recency_days)}", "At prediction cutoff")
    st.subheader("Customer Profile · Information Available Before Cutoff")
    a,b,c,d = st.columns(4)
    with a: kpi("COUNTRY", str(row.country), "Most frequent historical country")
    with b: kpi("HISTORICAL SPEND", f"£{row.historical_spend:,.2f}", "Pre-cutoff valid sales")
    with c: kpi("PURCHASE ORDERS", f"{int(row.orders):,}", "Distinct invoices")
    with d: kpi("AVERAGE ORDER VALUE", f"£{row.avg_order_value:,.2f}", "Historical spend / orders")
    if not pre_tx.empty:
        hist = pre_tx[pre_tx["CustomerID"] == chosen_id].copy()
        if not hist.empty:
            hist = hist.groupby(hist["InvoiceDate"].dt.to_period("M").dt.to_timestamp())["Revenue"].sum().reset_index()
            hist.columns = ["Month", "Revenue"]
            with st.container(border=True):
                st.subheader("Purchase History")
                fig = px.bar(hist, x="Month", y="Revenue", color_discrete_sequence=[CHART], labels={"Revenue":"Revenue (£)"})
                st.plotly_chart(style_fig(fig, 260), use_container_width=True)
    st.caption("Actual churn outcome is intentionally not shown in the customer recommendation view; it is reserved for retrospective model/policy evaluation.")

# ------------------------- POLICY COMPARISON -------------------------
elif page == "Policy Comparison":
    section("POLICY COMPARISON", "Evaluate which targeting strategy generates the strongest financial return.")
    st.title("Retention Strategy Comparison")
    l,r = st.columns(2)
    with l:
        fig = px.bar(result, x="policy_short", y="net_profit", color="net_profit", color_continuous_scale=[RED,"#D9CBB6",ACCENT], text_auto=".2f", labels={"policy_short":"Policy","net_profit":"Net profit ($)"}); fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with r:
        fig = px.bar(result, x="policy_short", y="roi", color="roi", color_continuous_scale=[RED,"#D9CBB6",GREEN], text=result["roi"].map(lambda x:f"{x:.1%}"), labels={"policy_short":"Policy","roi":"ROI"}); fig.update_layout(coloraxis_showscale=False, yaxis_tickformat=".0%")
        st.plotly_chart(style_fig(fig), use_container_width=True)
    metrics = st.columns(3)
    for col, (metric, label) in zip(metrics, [("targeted","Customers targeted"),("true_churners","True churners captured"),("spent","Campaign expenditure ($)")]):
        with col:
            fig = px.bar(result, x="policy_short", y=metric, color_discrete_sequence=[CHART], labels={"policy_short":"Policy",metric:label}, text_auto=".2s")
            st.plotly_chart(style_fig(fig,260), use_container_width=True)
    display = result[["policy","targeted","true_churners","spent","net_profit","roi"]].rename(columns={"policy":"Policy","targeted":"Customers targeted","true_churners":"True churners captured","spent":"Campaign spend ($)","net_profit":"Net profit ($)","roi":"ROI"})
    display["ROI"] = display["ROI"].map(lambda x:f"{x:.1%}")
    st.dataframe(display, hide_index=True, use_container_width=True)
    st.markdown(f"<div class='panel'><div class='eyebrow'>BUSINESS READOUT</div><b>{best_name}</b> currently leads with <b>${best['net_profit']:,.2f}</b> simulated net profit and <b>{best['roi']:.1%}</b> ROI. The main business risk is that save rate and expected future spend are assumptions; actual campaign outcomes may differ.</div>", unsafe_allow_html=True)

# ------------------------- CHURN ANALYTICS -------------------------
elif page == "Churn Analytics":
    section("CHURN ANALYTICS", "Understand risk concentration, customer value and potential retention priorities.")
    st.title("Churn Risk Analytics")
    risk = customers.copy()
    risk["Risk category"] = pd.cut(risk["p_churn"], bins=[-0.001,.3,.6,1.001], labels=["Low","Medium","High"])
    a,b,c = st.columns(3)
    with a: kpi("LOW RISK", f"{(risk['Risk category']=='Low').sum():,}", "Predicted churn < 30%")
    with b: kpi("MEDIUM RISK", f"{(risk['Risk category']=='Medium').sum():,}", "Predicted churn 30–60%")
    with c: kpi("HIGH RISK", f"{(risk['Risk category']=='High').sum():,}", "Predicted churn > 60%")
    l,r = st.columns(2)
    with l:
        with st.container(border=True):
            st.subheader("Churn Probability Distribution")
            fig = px.histogram(risk, x="p_churn", nbins=25, color_discrete_sequence=[ACCENT], labels={"p_churn":"Predicted churn probability","count":"Customers"})
            st.plotly_chart(style_fig(fig), use_container_width=True)
    with r:
        with st.container(border=True):
            st.subheader("Customer Risk Segments")
            counts = risk["Risk category"].value_counts().reindex(["Low","Medium","High"],fill_value=0).rename_axis("Risk").reset_index(name="Customers")
            fig = px.pie(counts, names="Risk", values="Customers", hole=.62, color="Risk", color_discrete_map={"Low":BEIGE,"Medium":ACCENT,"High":RED})
            st.plotly_chart(style_fig(fig), use_container_width=True)
    with st.container(border=True):
        st.subheader("Customer Value vs Churn Risk")
        scatter = risk.copy()
        scatter["Customer value proxy"] = scatter["spend_90"].clip(lower=0)
        fig = px.scatter(scatter, x="spend_90", y="p_churn", size="spend_90", color="Risk category", hover_data=["CustomerID","recency_days"], color_discrete_map={"Low":BEIGE,"Medium":ACCENT,"High":RED}, labels={"spend_90":"Last 90-day spend (£)","p_churn":"Predicted churn probability"}, size_max=24, opacity=.7)
        st.plotly_chart(style_fig(fig,420), use_container_width=True)
    st.caption("Risk bands are dashboard interpretation thresholds: Low <30%, Medium 30–60%, High >60%. They do not change the trained model.")
    if "frequency" in risk.columns:
        st.subheader("One-time vs Repeat Customers")
        seg = risk.assign(Segment=risk["frequency"].apply(lambda x:"One-time" if x <= 1 else "Repeat")).groupby("Segment",as_index=False).agg(Customers=("CustomerID","count"),Average_Churn=("p_churn","mean"))
        seg["Average churn"] = seg.pop("Average_Churn").map(lambda x:f"{x:.1%}")
        st.dataframe(seg,hide_index=True,use_container_width=True)

# ------------------------- MODEL PERFORMANCE -------------------------
elif page == "Model Performance":
    section("MODEL PERFORMANCE", "Out-of-time evaluation · recency baseline compared with regularised logistic regression.")
    st.title("Model Performance")
    if scores.empty:
        st.warning("reports/model_scores.csv is unavailable. Run src/model.py.")
    else:
        scores["test_cutoff"] = pd.to_datetime(scores["test_cutoff"], errors="coerce")
        latest = scores[scores["test_cutoff"] == scores["test_cutoff"].max()].copy()
        st.markdown(f"**Latest test cutoff:** {scores['test_cutoff'].max():%d %B %Y} · next 90-day outcome window")
        for metric, label, fmt in [("pr_auc","PR-AUC",".3f"),("roc_auc","ROC-AUC",".3f"),("brier","Brier Score",".3f")]:
            c1,c2 = st.columns(2)
            for col, (_, rr) in zip([c1,c2], latest.iterrows()):
                with col: kpi(f"{rr['method'].replace('_',' ').upper()} · {label}", format(rr[metric],fmt), "Out-of-time test metric")
        with st.container(border=True):
            st.subheader("Metric Comparison Across Test Cutoffs")
            long = scores.melt(id_vars=["test_cutoff","method"],value_vars=["pr_auc","roc_auc","brier"],var_name="Metric",value_name="Score")
            fig = px.line(long,x="test_cutoff",y="Score",color="method",symbol="Metric",facet_row="Metric",markers=True,color_discrete_map={"recency_rule":BEIGE,"logistic":ACCENT},labels={"test_cutoff":"Test cutoff","Score":"Score","method":"Model"})
            st.plotly_chart(style_fig(fig,480),use_container_width=True)
        st.subheader("Out-of-Time Evaluation Table")
        show = scores.copy(); show["test_cutoff"] = show["test_cutoff"].dt.strftime("%d %b %Y")
        st.dataframe(show.rename(columns={"test_cutoff":"Test cutoff","method":"Method","pr_auc":"PR-AUC","roc_auc":"ROC-AUC","brier":"Brier score","actual_churn":"Actual churn rate","predicted_churn":"Mean predicted churn"}).style.format({"PR-AUC":"{:.3f}","ROC-AUC":"{:.3f}","Brier score":"{:.3f}","Actual churn rate":"{:.1%}","Mean predicted churn":"{:.1%}"}),hide_index=True,use_container_width=True)
    rel = ROOT / "reports" / "reliability.png"
    if rel.exists():
        with st.container(border=True):
            st.subheader("Reliability / Calibration")
            st.image(str(rel),use_container_width=True)
    st.info("Precision-recall curve, ROC curve and confusion matrix are not currently saved by the modelling pipeline. This page does not fabricate them; the existing saved metrics and calibration plot are shown.")

# ------------------------- DATA QUALITY -------------------------
elif page == "Data Quality":
    section("DATA QUALITY", "Cleaning reconciliation and dataset integrity for the UCI Online Retail II source.")
    st.title("Data Quality & Preparation")
    if quality.empty:
        st.warning("reports/data_quality.csv is unavailable. Run src/clean.py.")
    else:
        raw = quality.iloc[0]
        clean = quality[quality["step"].str.lower().eq("clean output")]
        final_rows = int(clean.iloc[-1]["rows"]) if not clean.empty else int(quality.iloc[-1]["rows"])
        final_rev = float(clean.iloc[-1]["revenue"]) if not clean.empty else float(quality.iloc[-1]["revenue"])
        c1,c2,c3,c4 = st.columns(4)
        with c1: kpi("RAW INPUT ROWS",f"{int(raw['rows']):,}","Source transactions")
        with c2: kpi("CLEAN ROWS",f"{final_rows:,}","After documented exclusions")
        with c3: kpi("UNIQUE CUSTOMERS",f"{pred.CustomerID.nunique():,}","Final test population count shown separately in overview")
        with c4: kpi("CLEAN REVENUE",f"£{final_rev:,.0f}","Reconciled clean dataset revenue")
        with st.container(border=True):
            st.subheader("Cleaning Reconciliation")
            st.dataframe(quality.rename(columns={"step":"Cleaning step","rows":"Row change / count","revenue":"Revenue change / total (£)"}),hide_index=True,use_container_width=True)
            removal = quality[~quality["step"].str.lower().isin(["raw input","clean output"])].copy()
            removal["Rows affected"] = removal["rows"].abs()
            fig = px.bar(removal,x="step",y="Rows affected",color_discrete_sequence=[CHART],labels={"step":"Cleaning operation","Rows affected":"Rows affected"},text_auto=True)
            st.plotly_chart(style_fig(fig,300),use_container_width=True)
        st.markdown("**Cleaning decisions**")
        st.write("Exact duplicates, non-product codes, non-positive prices and missing Customer IDs are excluded in the recorded sequence. Cancellation transactions are retained and flagged for temporal accounting; they are not counted as deleted rows in this reconciliation.")
        st.caption("The customer count above is the unique customer count in the test prediction population. It is not presented as the full cleaned-dataset customer count.")

# ------------------------- CAMPAIGN SETTINGS -------------------------
elif page == "Campaign Settings":
    section("CAMPAIGN SETTINGS", "Scenario analysis using the assignment's expected-value formula and fixed budget constraint.")
    st.title("Retention Campaign Simulator")
    st.markdown("<div class='page-sub'>Adjust the assumptions in the campaign control panel above. Every change recalculates targeting, spend, profit and ROI.</div>",unsafe_allow_html=True)
    a,b,c,d = st.columns(4)
    with a: kpi("BUDGET",f"${budget:,.0f}","Maximum campaign allocation")
    with b: kpi("OFFER COST",f"${cost:,.2f}","Per targeted customer")
    with c: kpi("GROSS MARGIN",f"{margin:.0%}","Revenue margin assumption")
    with d: kpi("SAVE RATE",f"{save_rate:.0%}","Assumed intervention success")
    st.subheader("Policy outcomes under current assumptions")
    st.dataframe(result.rename(columns={"policy":"Policy","targeted":"Customers targeted","true_churners":"True churners captured","spent":"Campaign expenditure ($)","net_profit":"Net profit ($)","roi":"ROI"}).style.format({"Campaign expenditure ($)":"${:,.2f}","Net profit ($)":"${:,.2f}","ROI":"{:.1%}"}),hide_index=True,use_container_width=True)
    st.markdown("**Expected Net Value**")
    st.latex(r"P(Churn) \times Save\ Rate \times Gross\ Margin \times Expected\ Spend - Offer\ Cost")
    st.caption("Expected spend is the customer's last-90-day spend. Policy C targets positive expected-value customers, ranked by value, within the budget. Policies A and B retain their original ranking rules and budget cap.")

# ------------------------- Footer -------------------------
st.divider()
st.markdown(f"<div style='text-align:center;color:{MUTED};font-size:11px;padding:8px'>RETENTION INTELLIGENCE · ANTBOX &nbsp; | &nbsp; UCI ONLINE RETAIL II &nbsp; | &nbsp; TEST CUTOFF {cutoff:%d %b %Y}<br><span style='color:{ACCENT}'>Identify the customers worth saving, and make every retention dollar count.</span></div>",unsafe_allow_html=True)
