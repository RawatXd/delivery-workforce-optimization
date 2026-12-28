import numpy as np
import pandas as pd
import pyomo.environ as pyo


def build_partners(n_fixed=30, n_gig=20, seed=42):
    """Create synthetic partners with cost and availability (documented assumptions)."""
    rng = np.random.default_rng(seed)
    partners = []
    for i in range(n_fixed + n_gig):
        kind = "fixed" if i < n_fixed else "gig"
        cost = int(rng.integers(150, 201))
        if kind == "fixed":
            avail = [1 if 16 <= h <= 23 else 0 for h in range(24)]
        else:
            start = int(rng.integers(12, 21))
            length = int(rng.integers(4, 7))
            avail = [1 if start <= h < start + length else 0 for h in range(24)]
        partners.append({"partner_id": f"P{i+1:02d}", "type": kind, "cost": cost, "avail": avail})
    return partners


def hourly_demand(forecasts, date, mult=1.0):
    """Return a {(city, hour): orders} dict for one day of forecasts."""
    day = forecasts[forecasts["order_hour_start"].dt.strftime("%Y-%m-%d") == date].copy()
    day["hour"] = day["order_hour_start"].dt.hour
    return {
        (row["City"], int(row["hour"])): float(row["predicted_orders"]) * mult
        for _, row in day.iterrows()
    }


def solve_schedule(partners, demand, k=4, H_max=12, lam=1000, cost_mult=1.0):
    """Build and solve the workforce MILP. Returns (model, termination string)."""
    Z = ["Metropolitian", "Urban"]
    T = list(range(24))
    P = [p["partner_id"] for p in partners]
    info = {p["partner_id"]: p for p in partners}
    F = [p for p in P if info[p]["type"] == "fixed"]

    c = {p: info[p]["cost"] * cost_mult for p in P}
    a = {(p, t): info[p]["avail"][t] for p in P for t in T}
    s = {(p, t): a[p, t] if info[p]["type"] == "fixed" else 0 for p in P for t in T}

    m = pyo.ConcreteModel()
    m.P = pyo.Set(initialize=P)
    m.Z = pyo.Set(initialize=Z)
    m.T = pyo.Set(initialize=T)
    m.F = pyo.Set(initialize=F)
    m.x = pyo.Var(m.P, m.Z, m.T, domain=pyo.Binary)
    m.y = pyo.Var(m.P, m.T, domain=pyo.Binary)
    m.u = pyo.Var(m.Z, m.T, domain=pyo.NonNegativeReals)

    m.obj = pyo.Objective(
        expr=sum(c[p] * m.y[p, t] for p in P for t in T)
             + lam * sum(m.u[z, t] for z in Z for t in T),
        sense=pyo.minimize,
    )
    m.demand_cov = pyo.Constraint(m.Z, m.T, rule=lambda m, z, t:
        k * sum(m.x[p, z, t] for p in m.P) + m.u[z, t] >= demand[z, t])
    m.link = pyo.Constraint(m.P, m.T, rule=lambda m, p, t:
        sum(m.x[p, z, t] for z in m.Z) <= m.y[p, t])
    m.avail_cap = pyo.Constraint(m.P, m.T, rule=lambda m, p, t:
        m.y[p, t] <= a[p, t])
    m.max_hours = pyo.Constraint(m.P, rule=lambda m, p:
        sum(m.y[p, t] for t in m.T) <= H_max)
    m.fixed_shift = pyo.Constraint(m.F, m.T, rule=lambda m, p, t:
        m.y[p, t] == s[p, t])

    solver = pyo.SolverFactory("appsi_highs")
    result = solver.solve(m)
    term = str(result.solver.termination_condition)
    return m, term