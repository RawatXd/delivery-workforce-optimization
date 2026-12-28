import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from src.forecasting import metrics, chronological_split
from src.optimization import build_partners, hourly_demand, solve_schedule
from src.statistical_testing import compare_paired

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_metrics_perfect_forecast():
    y = np.array([10.0, 20.0, 30.0])
    result = metrics(y, y)
    assert result["MAE"] == 0
    assert result["RMSE"] == 0
    assert result["WAPE (%)"] == 0


def test_chronological_split_has_no_overlap_and_keeps_order():
    df = pd.DataFrame({
        "order_hour_start": pd.date_range("2022-01-01", periods=100, freq="h"),
        "orders": range(100),
    })
    train, val, test = chronological_split(df)
    assert len(train) + len(val) + len(test) == 100
    assert train["order_hour_start"].max() < val["order_hour_start"].min()
    assert val["order_hour_start"].max() < test["order_hour_start"].min()


def test_build_partners_counts_and_types():
    partners = build_partners()
    assert len(partners) == 50
    assert sum(p["type"] == "fixed" for p in partners) == 30
    assert all(len(p["avail"]) == 24 for p in partners)


def test_build_partners_is_reproducible():
    assert build_partners() == build_partners()


def test_hourly_demand_day_total():
    f = pd.read_csv(
        os.path.join(ROOT, "data", "processed", "demand_forecasts_test.csv"),
        parse_dates=["order_hour_start"],
    )
    d = hourly_demand(f, "2022-03-31")
    assert round(sum(d.values()), 2) == 896.16


def test_solver_reproduces_optimized_result():
    f = pd.read_csv(
        os.path.join(ROOT, "data", "processed", "demand_forecasts_test.csv"),
        parse_dates=["order_hour_start"],
    )
    d = hourly_demand(f, "2022-03-31")
    m, term = solve_schedule(build_partners(), d)
    unserved = sum(m.u[z, t].value for z in m.Z for t in m.T)
    assert "optimal" in term.lower()
    assert unserved == pytest.approx(13.38, abs=0.01)


def test_compare_paired_direction():
    base = np.array([10.0, 12.0, 9.0, 14.0, 11.0, 13.0])
    opt = np.array([2.0, 3.0, 1.0, 4.0, 2.0, 3.0])
    result = compare_paired(base, opt)
    assert result["mean_diff"] > 0
    assert result["ci_low"] > 0