import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from src.forecasting import metrics, chronological_split
from src.optimization import build_partners, hourly_demand
from src.simulation import run_scenario
from src.statistical_testing import compare_paired

st.set_page_config(page_title="Delivery Workforce Optimization", layout="wide")
st.title("Delivery Workforce Optimization")

page = st.sidebar.radio(
    "Section",
    [
        "1. Operations Overview",
        "2. Demand Forecasting",
        "3. Workforce Scheduling",
        "4. Scenario Simulation",
        "5. Statistical Validation",
    ],
)

K = 4  # orders per partner-hour
FEATURES = ["hour", "day_of_week", "is_weekend", "lag_1", "lag_24", "lag_168", "rolling_24_mean"]
LAM = 1000


@st.cache_data
def load_data():
    forecasts = pd.read_csv(
        "data/processed/demand_forecasts_test.csv", parse_dates=["order_hour_start"]
    )
    schedule = pd.read_csv("data/processed/optimized_schedule.csv")
    features = pd.read_csv(
        "data/processed/demand_features.csv", parse_dates=["order_hour_start"]
    )
    baseline = pd.read_csv("data/processed/baseline_schedule.csv")
    return forecasts, schedule, features, baseline


@st.cache_resource
def load_model():
    return joblib.load("models/random_forest_demand.pkl")


forecasts, schedule, features, baseline = load_data()
partners = build_partners()
demand = hourly_demand(forecasts, "2022-03-31")
ZONES = ["Metropolitian", "Urban"]
T = list(range(24))


def workforce_cost(partners, schedule):
    # Fixed-shift partners are paid for every hour of their shift, assigned or not
    fixed_cost = sum(
        p["cost"] * sum(p["avail"]) for p in partners if p["type"] == "fixed"
    )
    # Gig partners are paid only for the hours they were assigned
    gig_cost = schedule.loc[schedule["type"] == "gig", "cost"].sum()
    return fixed_cost + gig_cost


def hourly_unserved(sched):
    cap = sched.groupby(["city", "hour"]).size().mul(K)
    return np.array([
        sum(max(demand[z, t] - cap.get((z, t), 0), 0) for z in ZONES) for t in T
    ])


if page == "1. Operations Overview":
    st.header("Operations Overview (31 March 2022)")

    total_demand = sum(demand.values())
    unserved = hourly_unserved(schedule).sum()
    coverage = 100 * (1 - unserved / total_demand)

    partner_hours = len(schedule)
    available_hours = sum(sum(p["avail"]) for p in partners)
    utilization = 100 * partner_hours / available_hours
    cost = workforce_cost(partners, schedule)

    c1, c2, c3 = st.columns(3)
    c1.metric("Forecast orders", f"{total_demand:,.0f}")
    c2.metric("Partners available", len(partners))
    c3.metric("Partner-hours scheduled", partner_hours)

    c4, c5, c6 = st.columns(3)
    c4.metric("Workforce cost", f"{cost:,.0f}")
    c5.metric("Unserved orders", f"{unserved:,.2f}")
    c6.metric("Coverage", f"{coverage:.2f}%")

    st.metric(
        "Rider utilization (scheduled / available partner-hours)",
        f"{utilization:.1f}%",
    )

elif page == "2. Demand Forecasting":
    st.header("Demand Forecasting (test period, 30 Mar to 6 Apr 2022)")

    zone = st.selectbox("Zone", ["Metropolitian", "Urban"])
    zone_df = forecasts[forecasts["City"] == zone].sort_values("order_hour_start")

    st.subheader("Actual vs predicted orders over time")
    st.line_chart(zone_df.set_index("order_hour_start")[["orders", "predicted_orders"]])

    st.subheader("Average orders by hour of day")
    by_hour = (
        zone_df.assign(hour=zone_df["order_hour_start"].dt.hour)
        .groupby("hour")[["orders", "predicted_orders"]]
        .mean()
    )
    st.bar_chart(by_hour)

    st.subheader("Model performance on the test set (both zones)")
    _, _, test = chronological_split(features)
    rf = load_model()
    perf = {
        "Seasonal naive (lag 168)": metrics(test["orders"], test["lag_168"]),
        "Random Forest": metrics(test["orders"], rf.predict(test[FEATURES])),
    }
    st.table(pd.DataFrame(perf).T)

elif page == "3. Workforce Scheduling":
    st.header("Workforce Scheduling (31 March 2022, optimized)")

    grid = (
        schedule.groupby(["hour", "city"]).size().unstack(fill_value=0)
        .reindex(index=T, fill_value=0)
        .reindex(columns=ZONES, fill_value=0)
    )
    st.subheader("Partners assigned per hour and zone")
    st.bar_chart(grid)

    st.subheader("Demand coverage by hour")
    rows = []
    for hour in T:
        row = {"hour": hour}
        for z in ZONES:
            need = demand.get((z, hour), 0)
            cap_h = grid.loc[hour, z] * K
            row[f"{z} demand"] = round(need, 1)
            row[f"{z} covered"] = min(cap_h, need) if need > 0 else 0
        rows.append(row)
    coverage_df = pd.DataFrame(rows).set_index("hour")
    st.line_chart(coverage_df[[f"{z} demand" for z in ZONES] + [f"{z} covered" for z in ZONES]])

    st.subheader("Recommended shift assignments")
    st.dataframe(
        schedule.sort_values(["hour", "city", "partner_id"]).reset_index(drop=True),
        width="stretch",
    )

elif page == "4. Scenario Simulation":
    st.header("Scenario Simulation (31 March 2022)")

    st.subheader("Custom scenario")
    demand_pct = st.slider("Demand change (%)", -20, 50, 0, step=5)
    metro_pct = st.slider("Metropolitan evening spike, 17:00-23:00 (%)", 0, 100, 0, step=10)
    fixed_pct = st.slider("Fixed-shift partners removed (%)", 0, 50, 0, step=5)
    cap_pct = st.slider("Capacity change (%)", -30, 0, 0, step=5)
    cost_pct = st.slider("Workforce cost change (%)", -20, 50, 0, step=5)

    if st.button("Run custom scenario"):
        res = run_scenario(
            "Custom",
            partners,
            demand,
            demand_mult=1 + demand_pct / 100,
            metro_evening_mult=1 + metro_pct / 100,
            cap_mult=1 + cap_pct / 100,
            cost_mult=1 + cost_pct / 100,
            drop_fixed_frac=fixed_pct / 100,
        )
        st.dataframe(pd.DataFrame([res]), width="stretch")

    st.subheader("Preset scenarios from Notebook 09")
    if st.button("Run preset scenarios"):
        presets = [
            run_scenario("Normal", partners, demand),
            run_scenario("Demand +10%", partners, demand, demand_mult=1.10),
            run_scenario("Demand +20%", partners, demand, demand_mult=1.20),
            run_scenario("Demand +30%", partners, demand, demand_mult=1.30),
            run_scenario("Reduced availability (-10% fixed)", partners, demand, drop_fixed_frac=0.10),
            run_scenario("Metro evening spike (+50%)", partners, demand, metro_evening_mult=1.5),
            run_scenario("Adverse weather (+15% demand, -10% capacity)", partners, demand,
                         demand_mult=1.15, cap_mult=0.90),
            run_scenario("Higher workforce cost (+20%)", partners, demand, cost_mult=1.20),
        ]
        st.dataframe(pd.DataFrame(presets), width="stretch")

elif page == "5. Statistical Validation":
    st.header("Statistical Validation (31 March 2022, hourly pairs)")

    base_unserved = hourly_unserved(baseline)
    opt_unserved = hourly_unserved(schedule)

    res = compare_paired(base_unserved, opt_unserved)
    st.subheader("Unserved orders: baseline minus optimized")
    st.table(pd.DataFrame([{
        "mean difference (per hour)": res["mean_diff"],
        "95% CI low": res["ci_low"],
        "95% CI high": res["ci_high"],
        "paired t p-value": round(res["p_ttest"], 4),
        "Wilcoxon p-value": round(res["p_wilcoxon"], 4),
        "Cohen's d": res["cohens_d"],
    }]))

    st.subheader("Hourly unserved orders")
    st.line_chart(pd.DataFrame({
        "baseline": base_unserved,
        "optimized": opt_unserved,
    }, index=T))

    st.subheader("Business interpretation")
    st.write(
        f"Baseline leaves {base_unserved.sum():,.2f} orders unserved on 31 March 2022, "
        f"against {opt_unserved.sum():,.2f} for the optimized schedule, at a similar cost. "
        "The result comes from one day of synthetic partner data, so it shows a "
        "scheduling improvement in this model, not proven real-world impact."
    )