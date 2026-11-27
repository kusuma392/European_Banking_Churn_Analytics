"""
Customer Segmentation & Churn Pattern Analytics in European Banking
Run:
    pip install -r requirements.txt
    streamlit run app.py
Keep European_Bank.csv in the same folder, or upload a CSV in the sidebar.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="European Banking | Churn Analytics", page_icon="📊", layout="wide")

st.title("Customer Segmentation & Churn Pattern Analytics")
st.caption("European retail banking | Exploratory and descriptive analytics")

@st.cache_data
def load_data(file):
    data = pd.read_csv(file)
    required = {
        "CustomerId", "CreditScore", "Geography", "Gender", "Age", "Tenure",
        "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember",
        "EstimatedSalary", "Exited"
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    for col in ["Exited", "HasCrCard", "IsActiveMember"]:
        if not data[col].isin([0, 1]).all():
            raise ValueError(f"{col} must contain only 0 and 1.")
    data = data.drop(columns=["Surname"], errors="ignore").copy()
    data["AgeGroup"] = pd.cut(data["Age"], [0, 29, 45, 60, 200],
                              labels=["<30", "30-45", "46-60", "60+"])
    data["CreditBand"] = pd.cut(data["CreditScore"], [0, 579, 669, 900],
                                labels=["Low (<580)", "Medium (580-669)", "High (670+)"])
    data["TenureGroup"] = pd.cut(data["Tenure"], [-1, 2, 6, 20],
                                 labels=["New (0-2 yrs)", "Mid-term (3-6 yrs)", "Long-term (7+ yrs)"])
    positive = data.loc[data["Balance"] > 0, "Balance"]
    median_balance = positive.median() if len(positive) else 0
    data["BalanceSeg"] = np.where(data["Balance"] == 0, "Zero",
                           np.where(data["Balance"] < median_balance, "Low", "High"))
    data["Activity"] = data["IsActiveMember"].map({1: "Active", 0: "Inactive"})
    return data

uploaded = st.sidebar.file_uploader("Upload a customer CSV (optional)", type=["csv"])
try:
    if uploaded is not None:
        df = load_data(uploaded)
    else:
        df = load_data("European_Bank.csv")
except FileNotFoundError:
    st.info("Place European_Bank.csv beside app.py, or upload it using the sidebar.")
    st.stop()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

st.sidebar.header("Customer segment filters")
def choices(col):
    return sorted(df[col].dropna().unique().tolist(), key=str)

geo = st.sidebar.multiselect("Geography", choices("Geography"), default=choices("Geography"))
gender = st.sidebar.multiselect("Gender", choices("Gender"), default=choices("Gender"))
ages = st.sidebar.multiselect("Age group", [str(x) for x in df["AgeGroup"].cat.categories],
                              default=[str(x) for x in df["AgeGroup"].cat.categories])
credit = st.sidebar.multiselect("Credit band", [str(x) for x in df["CreditBand"].cat.categories],
                                default=[str(x) for x in df["CreditBand"].cat.categories])
tenure = st.sidebar.multiselect("Tenure group", [str(x) for x in df["TenureGroup"].cat.categories],
                                default=[str(x) for x in df["TenureGroup"].cat.categories])
balance = st.sidebar.multiselect("Balance segment", ["Zero", "Low", "High"], default=["Zero", "Low", "High"])
products = st.sidebar.multiselect("Products held", choices("NumOfProducts"), default=choices("NumOfProducts"))
activity = st.sidebar.multiselect("Activity", ["Active", "Inactive"], default=["Active", "Inactive"])

filtered = df[
    df["Geography"].isin(geo) & df["Gender"].isin(gender) &
    df["AgeGroup"].astype(str).isin(ages) & df["CreditBand"].astype(str).isin(credit) &
    df["TenureGroup"].astype(str).isin(tenure) & df["BalanceSeg"].isin(balance) &
    df["NumOfProducts"].isin(products) & df["Activity"].isin(activity)
].copy()

if filtered.empty:
    st.warning("No customers match the selected filters.")
    st.stop()

bank_rate = df["Exited"].mean()
churn_rate = filtered["Exited"].mean()
p75 = df["Balance"].quantile(.75)
high_value = filtered[filtered["Balance"] >= p75]
inactive = filtered[filtered["Activity"] == "Inactive"]
active = filtered[filtered["Activity"] == "Active"]
inactive_rate = inactive["Exited"].mean() if len(inactive) else np.nan
active_rate = active["Exited"].mean() if len(active) else np.nan
engagement_ratio = inactive_rate / active_rate if pd.notna(active_rate) and active_rate > 0 else np.nan
churned_balance = filtered.loc[filtered["Exited"] == 1, "Balance"].sum()
balance_total = filtered["Balance"].sum()

k = st.columns(5)
k[0].metric("Churn rate", f"{churn_rate:.1%}", f"{churn_rate-bank_rate:+.1%} vs full dataset", delta_color="inverse")
k[1].metric("Customers", f"{len(filtered):,}")
k[2].metric("Churned customers", f"{int(filtered['Exited'].sum()):,}")
k[3].metric("High-balance churn rate", f"{high_value['Exited'].mean():.1%}" if len(high_value) else "N/A")
k[4].metric("Churned-customer balance", f"€{churned_balance:,.0f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Overview", "Geography", "Age & Tenure", "High-value Explorer", "Drill-down"]
)

def segment_summary(data, col):
    out = data.groupby(col, observed=True)["Exited"].agg(
        Customers="size", Churned="sum", ChurnRate="mean"
    ).reset_index()
    out["ChurnShare"] = out["Churned"] / max(int(data["Exited"].sum()), 1)
    return out

with tab1:
    left, right = st.columns(2)
    dim = left.selectbox("Choose segmentation dimension",
                         ["Geography", "Gender", "AgeGroup", "CreditBand", "TenureGroup",
                          "BalanceSeg", "NumOfProducts", "Activity"])
    summary = segment_summary(filtered, dim)
    fig = px.bar(summary, x=dim, y="ChurnRate", text=summary["ChurnRate"].map("{:.1%}".format),
                 title=f"Churn rate by {dim}")
    fig.add_hline(y=bank_rate, line_dash="dash", annotation_text="Full dataset average")
    fig.update_yaxes(tickformat=".0%")
    left.plotly_chart(fig, use_container_width=True)
    right.plotly_chart(px.pie(summary, names=dim, values="Churned",
                              title="Share of churned customers by segment"), use_container_width=True)
    st.dataframe(summary.style.format({"ChurnRate":"{:.1%}", "ChurnShare":"{:.1%}"}),
                 use_container_width=True)
    profile = filtered.groupby(filtered["Exited"].map({0:"Retained",1:"Churned"}))[
        ["CreditScore","Age","Tenure","Balance","EstimatedSalary","NumOfProducts"]
    ].mean().round(1)
    st.subheader("Average customer profile: retained vs churned")
    st.dataframe(profile, use_container_width=True)

with tab2:
    by_geo = filtered.groupby("Geography").agg(
        Customers=("Exited","size"), Churned=("Exited","sum"),
        ChurnRate=("Exited","mean"), AverageBalance=("Balance","mean")
    ).reset_index()
    by_geo["GeographicRiskIndex"] = by_geo["ChurnRate"] / bank_rate if bank_rate else np.nan
    a, b = st.columns(2)
    a.plotly_chart(px.bar(by_geo, x="Geography", y="ChurnRate", text=by_geo["ChurnRate"].map("{:.1%}".format),
                          title="Churn rate by country").update_yaxes(tickformat=".0%"),
                   use_container_width=True)
    b.plotly_chart(px.bar(by_geo, x="Geography", y="GeographicRiskIndex",
                          text=by_geo["GeographicRiskIndex"].map("{:.2f}".format),
                          title="Geographic risk index (1.0 = full dataset average)"),
                   use_container_width=True)
    heat = filtered.pivot_table(index="Geography", columns="AgeGroup", values="Exited",
                                aggfunc="mean", observed=True)
    st.plotly_chart(px.imshow(heat, text_auto=".1%", color_continuous_scale="Reds",
                              title="Churn rate: geography × age group"), use_container_width=True)
    st.dataframe(by_geo.style.format({"ChurnRate":"{:.1%}","AverageBalance":"{:,.0f}",
                                      "GeographicRiskIndex":"{:.2f}"}), use_container_width=True)

with tab3:
    a, b = st.columns(2)
    for col, title, slot in [("AgeGroup","Churn by age group",a),("TenureGroup","Churn by tenure group",b)]:
        t = segment_summary(filtered, col)
        slot.plotly_chart(px.bar(t, x=col, y="ChurnRate",
                                 text=t["ChurnRate"].map("{:.1%}".format), title=title)
                          .update_yaxes(tickformat=".0%"), use_container_width=True)
    cross = filtered.pivot_table(index="TenureGroup", columns="AgeGroup", values="Exited",
                                 aggfunc="mean", observed=True)
    st.plotly_chart(px.imshow(cross, text_auto=".1%", color_continuous_scale="Reds",
                              title="Churn interaction: tenure × age"), use_container_width=True)
    combo = filtered.groupby(["NumOfProducts","Activity"], observed=True)["Exited"].mean().reset_index()
    st.plotly_chart(px.bar(combo, x="NumOfProducts", y="Exited", color="Activity", barmode="group",
                           title="Churn by number of products and activity").update_yaxes(tickformat=".0%"),
                    use_container_width=True)

with tab4:
    threshold = st.slider("High-balance threshold (€)", 0, int(max(df["Balance"].max(), 0)),
                          int(p75), step=5000)
    hv = filtered[filtered["Balance"] >= threshold].copy()
    a,b,c = st.columns(3)
    a.metric("High-balance customers", f"{len(hv):,}")
    b.metric("High-balance churn rate", f"{hv['Exited'].mean():.1%}" if len(hv) else "N/A")
    c.metric("Balance held by churned customers", f"€{hv.loc[hv['Exited']==1,'Balance'].sum():,.0f}")
    sample = hv.sample(min(len(hv), 3000), random_state=1) if len(hv) else hv
    if len(sample):
        sample["Churn status"] = sample["Exited"].map({0:"Retained",1:"Churned"})
        st.plotly_chart(px.scatter(sample, x="EstimatedSalary", y="Balance", color="Churn status",
                                   opacity=.65, title="Salary vs balance: high-balance customers"),
                        use_container_width=True)
    st.subheader("High-balance churners")
    columns = ["CustomerId","Geography","Gender","Age","Tenure","Balance","EstimatedSalary",
               "NumOfProducts","Activity"]
    st.dataframe(hv[hv["Exited"]==1].sort_values("Balance",ascending=False)[columns].head(200),
                 use_container_width=True)

with tab5:
    a,b = st.columns(2)
    row_dim = a.selectbox("Rows", ["Geography","Gender","AgeGroup","CreditBand","TenureGroup",
                                   "BalanceSeg","NumOfProducts","Activity"], index=0)
    col_dim = b.selectbox("Columns", ["Gender","Geography","AgeGroup","CreditBand","TenureGroup",
                                      "BalanceSeg","NumOfProducts","Activity"], index=1)
    pivot = filtered.pivot_table(index=row_dim, columns=col_dim, values="Exited",
                                 aggfunc="mean", observed=True)
    counts = filtered.pivot_table(index=row_dim, columns=col_dim, values="Exited",
                                  aggfunc="size", observed=True)
    st.plotly_chart(px.imshow(pivot, text_auto=".1%", color_continuous_scale="Reds",
                              title=f"Churn rate: {row_dim} × {col_dim}"), use_container_width=True)
    st.caption("Customer counts for each segment (small groups should be interpreted cautiously).")
    st.dataframe(counts, use_container_width=True)
    st.download_button("Download filtered customer data",
                       filtered.to_csv(index=False).encode("utf-8"),
                       "filtered_customers.csv", "text/csv")

st.divider()
st.caption("This dashboard describes patterns in the supplied dataset. It does not predict future churn or establish causation.")
