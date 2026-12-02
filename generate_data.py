"""
Synthetic data generator for the Stochastic Inventory Optimization project.
Produces 2,294 SKUs with 104 weeks of demand history (Aug 2024 - Jul 2026).
Seeded for reproducibility.
"""
import numpy as np, pandas as pd

SEED = 42
N_SKU, N_WEEKS = 2294, 104
rng = np.random.default_rng(SEED)

# ---------- SKU master ----------
cats = {   # name: (share, median weekly demand, demand CV range, unit cost lognorm(mu,sigma), seasonal amp, lead time mean (days), intermittent prob)
    "Electronics":      (0.14, 40, (0.25, 0.60), (4.6, 0.7), 0.10, 21, 0.03),
    "Apparel":          (0.18, 55, (0.35, 0.80), (3.2, 0.5), 0.35, 28, 0.05),
    "Home & Kitchen":   (0.16, 60, (0.20, 0.50), (3.0, 0.6), 0.15, 14, 0.05),
    "Grocery":          (0.14, 180, (0.15, 0.40), (1.4, 0.5), 0.10, 5, 0.01),
    "Health & Beauty":  (0.12, 70, (0.20, 0.50), (2.4, 0.5), 0.12, 10, 0.04),
    "Industrial Parts": (0.14, 12, (0.50, 1.20), (4.0, 0.9), 0.05, 35, 0.35),
    "Toys & Seasonal":  (0.12, 30, (0.50, 1.00), (2.8, 0.6), 0.60, 30, 0.12),
}
names = list(cats)
shares = np.array([cats[c][0] for c in names]); shares /= shares.sum()
cat_idx = rng.choice(len(names), size=N_SKU, p=shares)
category = np.array(names)[cat_idx]

rows = []
for i in range(N_SKU):
    share, med, cvr, (cm, cs), amp, lt, p_int = cats[category[i]]
    base = med * rng.lognormal(0, 1.1)                       # heavy-tailed volume -> Pareto-like ABC
    cv = rng.uniform(*cvr)
    unit_cost = round(float(np.clip(rng.lognormal(cm, cs), 0.5, 3000)), 2)
    margin = rng.uniform(0.15, 0.55)
    lead = max(2, int(round(rng.normal(lt, lt * 0.25))))
    rows.append(dict(
        sku_id=f"SKU{i+1:05d}", category=category[i], supplier=f"SUP{rng.integers(1,41):02d}",
        unit_cost=unit_cost, unit_price=round(unit_cost / (1 - margin), 2),
        lead_time_days=lead, lead_time_std_days=round(lead * rng.uniform(0.08, 0.30), 2),
        order_cost=round(float(rng.choice([25, 40, 60, 90, 150], p=[.2, .3, .25, .15, .1])), 2),
        holding_cost_rate=round(rng.uniform(0.18, 0.30), 3),
        shortage_cost_per_unit=round(unit_cost * rng.uniform(0.3, 1.2), 2),
        min_order_qty=int(rng.choice([1, 6, 12, 24, 50], p=[.35, .2, .2, .15, .1])),
        shelf_life_days=int(rng.choice([0], )) if category[i] != "Grocery" else int(rng.choice([30, 60, 90, 180])),
        _base=base, _cv=cv, _amp=amp, _pint=p_int, _phase=rng.uniform(0, 2*np.pi),
        _trend=rng.normal(0, 0.0012)))
master = pd.DataFrame(rows)

# ---------- Weekly demand (negative binomial with seasonality & trend) ----------
weeks = pd.date_range("2024-08-05", periods=N_WEEKS, freq="W-MON")
t = np.arange(N_WEEKS)
demand = np.zeros((N_SKU, N_WEEKS), dtype=int)
for i, r in master.iterrows():
    seas = 1 + r._amp * np.sin(2*np.pi*t/52 + r._phase)
    mu = np.clip(r._base * seas * (1 + r._trend * t), 0.2, None)
    # NB parametrised by mean & CV:  var = (cv*mu)^2 -> r = mu^2/(var-mu)
    var = np.maximum((r._cv * mu) ** 2, mu * 1.05)
    n = mu**2 / (var - mu); p = n / (n + mu)
    d = rng.negative_binomial(n, p)
    if r._pint > 0.1:                                         # lumpy / intermittent items
        d = d * (rng.random(N_WEEKS) > min(r._pint * 1.6, 0.6))
    # promo spikes & rare stock-out/bulk orders
    spikes = rng.random(N_WEEKS) < 0.015
    d = np.where(spikes, (d * rng.uniform(2, 4, N_WEEKS)).astype(int), d)
    demand[i] = d

# ---------- Inject realistic data-quality issues (for EDA cleaning) ----------
master["on_hand_units"] = [int(max(0, rng.normal(demand[i, -8:].mean() * 5, demand[i, -8:].mean() * 2))) for i in range(N_SKU)]
master["current_policy"] = rng.choice(["(s,Q)", "(R,S)"], size=N_SKU, p=[0.6, 0.4])
master["review_period_days"] = np.where(master.current_policy == "(R,S)", rng.choice([7, 14, 28], size=N_SKU), 0)
master = master.drop(columns=[c for c in master if c.startswith("_")])
na_idx = rng.choice(N_SKU, 18, replace=False);  master.loc[na_idx, "lead_time_std_days"] = np.nan
na_idx = rng.choice(N_SKU, 9, replace=False);   master.loc[na_idx, "supplier"] = None
dem = pd.DataFrame(demand, columns=[w.strftime("%Y-%m-%d") for w in weeks])
neg = rng.choice(N_SKU, 12, replace=False)
for k in neg: dem.iloc[k, rng.integers(0, N_WEEKS)] = -int(rng.integers(1, 15))  # returns booked as negative demand
dem.insert(0, "sku_id", master.sku_id.values)

master.to_csv("sku_master.csv", index=False)
dem.to_csv("weekly_demand.csv", index=False)
print(master.shape, dem.shape, "total units:", demand.sum())
