"""
Restaurant Growth Potential Dashboard
SkyCity Auckland Restaurants & Bars

Run locally:   streamlit run app.py
Needs restaurants_final.csv in the same folder as this file.
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import PowerTransformer

st.set_page_config(page_title="Restaurant Growth Potential", layout="wide")

# ---------- constants ----------
# The 10 features used for clustering (needed to rebuild the cluster map coordinates)
FEATURES = ["GrowthFactor", "AOV", "MonthlyOrders", "InStorePct", "AggregatorPct",
            "COGSRate", "OPEXRate", "CommissionRate", "DeliveryRadiusKM", "TotalNetProfit"]

# The four GPI pillars and their readable labels
PILLARS = ["S_growth", "S_cost", "S_channel", "S_logistics"]
PILLAR_LABELS = ["Growth momentum", "Cost resilience", "Channel balance", "Logistics scalability"]

REC_TEXT = {
    "Optimize": "Profitable and balanced across channels. Ready to scale: invest in growth.",
    "Rebalance channels": "Profitable, but 65% or more of orders come from Uber Eats and DoorDash, "
                          "which earn margins below 1%. Shift demand to in-store and self-delivery.",
    "Hold / stabilize": "Negative total net profit. Fix the cost structure (COGS and OPEX) "
                        "before any expansion.",
}


# ---------- data ----------
@st.cache_data
def load_data():
    df = pd.read_csv(Path(__file__).parent / "restaurants_final.csv")
    # Rebuild the PCA map coordinates from the clustering features (same method as the notebook)
    scaled = PowerTransformer().fit_transform(df[FEATURES])
    pca = PCA(n_components=2, random_state=42).fit(scaled)
    coords = pca.transform(scaled)
    df["PC1"], df["PC2"] = coords[:, 0], coords[:, 1]
    return df, pca.explained_variance_ratio_


df, evr = load_data()

# ---------- sidebar filters ----------
st.sidebar.header("Filters")
subregions = st.sidebar.multiselect("Subregion", sorted(df["Subregion"].unique()),
                                    default=sorted(df["Subregion"].unique()))
cuisines = st.sidebar.multiselect("Cuisine", sorted(df["CuisineType"].unique()),
                                  default=sorted(df["CuisineType"].unique()))
segments = st.sidebar.multiselect("Segment", sorted(df["Segment"].unique()),
                                  default=sorted(df["Segment"].unique()))

f = df[df["Subregion"].isin(subregions) & df["CuisineType"].isin(cuisines) & df["Segment"].isin(segments)]

st.title("Restaurant Growth Potential Dashboard")
st.caption("SkyCity Auckland Restaurants & Bars: clusters, Growth Potential Index (GPI), and strategy")

if f.empty:
    st.warning("No restaurants match these filters. Widen the selection in the sidebar.")
    st.stop()

# Restaurant picker (only restaurants that pass the filters)
f = f.assign(Label=f["RestaurantID"].astype(str) + " - " + f["RestaurantName"])
choice = st.sidebar.selectbox("Select a restaurant", f.sort_values("GPI", ascending=False)["Label"])
row = f[f["Label"] == choice].iloc[0]

# ---------- headline numbers ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Restaurants", f"{len(f):,}")
c2.metric("Average GPI", f"{f['GPI'].mean():.1f}")
c3.metric("Loss-making", f"{(f['TotalNetProfit'] < 0).mean() * 100:.1f}%")
c4.metric("Avg aggregator share", f"{f['AggDependence'].mean() * 100:.1f}%")

tab_map, tab_score, tab_radar, tab_strategy = st.tabs(
    ["Cluster map", "Growth scorecards", "Growth drivers (radar)", "Strategy panel"])

# ---------- 1. cluster map ----------
with tab_map:
    fig = px.scatter(
        f, x="PC1", y="PC2", color="ClusterName",
        hover_data={"RestaurantName": True, "GPI": ":.1f", "Recommendation": True,
                    "PC1": False, "PC2": False},
        labels={"PC1": f"PC1 ({evr[0] * 100:.1f}% of variance)",
                "PC2": f"PC2 ({evr[1] * 100:.1f}% of variance)", "ClusterName": "Cluster"},
        height=550)
    fig.update_traces(marker=dict(size=7, opacity=0.75))
    # highlight the selected restaurant
    fig.add_trace(go.Scatter(x=[row["PC1"]], y=[row["PC2"]], mode="markers",
                             marker=dict(size=16, color="black", symbol="star"),
                             name="Selected restaurant"))
    st.plotly_chart(fig, width="stretch")
    st.caption("Each dot is a restaurant, placed by its first two principal components. "
               "Clusters 1 and 3 overlap because they are similar apart from order value and growth.")

# ---------- 2. scorecards ----------
with tab_score:
    st.subheader(f"Scorecard: {row['RestaurantName']}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("GPI (0-100)", f"{row['GPI']:.1f}")
    m2.metric("Total net profit", f"${row['TotalNetProfit']:,.0f}")
    m3.metric("Aggregator share", f"{row['AggDependence'] * 100:.0f}%")
    m4.metric("Growth factor", f"{row['GrowthFactor']:.2f}")
    st.write(f"**Cluster:** {row['ClusterName']}  |  **Segment:** {row['Segment']}  |  "
             f"**Cuisine:** {row['CuisineType']}  |  **Subregion:** {row['Subregion']}")

    show_cols = ["RestaurantID", "RestaurantName", "ClusterName", "GPI", "TotalNetProfit",
                 "Recommendation"]
    left, right = st.columns(2)
    left.markdown("**Top 10 by GPI**")
    left.dataframe(f.sort_values("GPI", ascending=False).head(10)[show_cols].round(1),
                   hide_index=True, width="stretch")
    right.markdown("**Bottom 10 by GPI**")
    right.dataframe(f.sort_values("GPI").head(10)[show_cols].round(1),
                    hide_index=True, width="stretch")

# ---------- 3. radar charts ----------
def radar(traces):
    fig = go.Figure()
    for name, values in traces:
        fig.add_trace(go.Scatterpolar(r=list(values) + [values[0]],
                                      theta=PILLAR_LABELS + [PILLAR_LABELS[0]],
                                      fill="toself", name=name, opacity=0.55))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100])), height=480,
                      legend=dict(orientation="h", y=-0.1))
    return fig


with tab_radar:
    st.subheader("What drives the GPI")
    st.caption("Each axis is a 0-100 percentile score. The GPI is the average of the four pillars.")
    a, b = st.columns(2)
    cluster_avg = df[df["ClusterName"] == row["ClusterName"]][PILLARS].mean()
    overall_avg = df[PILLARS].mean()
    a.markdown("**Selected restaurant vs. its cluster vs. all restaurants**")
    a.plotly_chart(radar([(row["RestaurantName"], row[PILLARS].astype(float).values),
                          (f"{row['ClusterName']} (avg)", cluster_avg.values),
                          ("All restaurants (avg)", overall_avg.values)]),
                   width="stretch")
    b.markdown("**Compare clusters (average of the filtered restaurants)**")
    traces = [(name, g[PILLARS].mean().values) for name, g in f.groupby("ClusterName")]
    b.plotly_chart(radar(traces), width="stretch")

# ---------- 4. strategy panel ----------
with tab_strategy:
    st.subheader("Strategic recommendation")
    rec = row["Recommendation"]
    st.success(f"**{row['RestaurantName']}: {rec}**  \n{REC_TEXT[rec]}")

    counts = f.groupby(["ClusterName", "Recommendation"]).size().reset_index(name="Restaurants")
    fig = px.bar(counts, x="ClusterName", y="Restaurants", color="Recommendation",
                 barmode="stack", labels={"ClusterName": "Cluster"}, height=420)
    st.plotly_chart(fig, width="stretch")

    with st.expander("How recommendations are assigned"):
        st.markdown(
            "1. **Hold / stabilize:** total net profit below zero.\n"
            "2. **Rebalance channels:** profitable, with 65% or more of orders from Uber Eats and DoorDash.\n"
            "3. **Optimize:** profitable with less than 65% aggregator share.\n\n"
            + "\n\n".join(f"**{k}**: {v}" for k, v in REC_TEXT.items()))

    export = f[["RestaurantID", "RestaurantName", "CuisineType", "Segment", "Subregion",
                "ClusterName", "GPI", "TotalNetProfit", "Recommendation"]]
    st.download_button("Download filtered results (CSV)", export.to_csv(index=False),
                       file_name="restaurant_recommendations.csv", mime="text/csv")
