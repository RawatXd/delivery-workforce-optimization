import pandas as pd

from src.optimization import solve_schedule


def run_scenario(name, partners, demand, demand_mult=1.0, metro_evening_mult=1.0,
                 cap_mult=1.0, cost_mult=1.0, drop_fixed_frac=0.0,
                 k=4, H_max=12, lam=1000):
    """Apply one scenario's adjustments, solve the MILP, and return a summary row."""
    Z = ["Metropolitian", "Urban"]
    T = list(range(24))

    d_s = {}
    for z in Z:
        for t in T:
            v = demand[z, t] * demand_mult
            if z == "Metropolitian" and 17 <= t <= 23:
                v *= metro_evening_mult
            d_s[z, t] = v

    fixed_ids = [p["partner_id"] for p in partners if p["type"] == "fixed"]
    keep = set(fixed_ids[: int(round(len(fixed_ids) * (1 - drop_fixed_frac)))])
    kept = [p for p in partners if p["type"] == "gig" or p["partner_id"] in keep]

    scen_partners = [dict(p, cost=p["cost"] * cost_mult) for p in kept]

    m, term = solve_schedule(scen_partners, d_s, k=k * cap_mult, H_max=H_max, lam=lam)

    total = sum(d_s.values())
    unserved = sum(m.u[z, t].value for z in Z for t in T)
    return {
        "scenario": name,
        "termination": term,
        "demand": round(total, 2),
        "unserved": round(unserved, 2),
        "coverage_%": round(100 * (1 - unserved / total), 2),
    }