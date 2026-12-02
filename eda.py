# %% [markdown]
# # Stochastic Inventory Optimization - Exploratory Data Analysis
# Dataset: 2,294 SKUs x 104 weeks of demand. Run top-to-bottom (works as a script or as VS Code / Jupytext cells).

# %% Imports & config
import os, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
OUT = "eda_outputs"; os.makedirs(OUT, exist_ok=True)
def save(name): plt.tight_layout(); plt.savefig(f"{OUT}/{name}.png", dpi=130); plt.close()

# %% 1. Load data
master = pd.read_csv("sku_master.csv")
dem = pd.read_csv("weekly_demand.csv").set_index("sku_id")
dem.columns = pd.to_datetime(dem.columns)
print("SKU master:", master.shape, "| Weekly demand:", dem.shape)
print("Period:", dem.columns.min().date(), "->", dem.columns.max().date())

# %% 2. Data quality audit
audit = pd.DataFrame({"missing": master.isna().sum(), "missing_%": (master.isna().mean()*100).round(2),
                      "dtype": master.dtypes.astype(str)})
print(audit[audit.missing > 0])
print("Duplicate SKUs:", master.sku_id.duplicated().sum())
print("Negative demand cells:", int((dem < 0).sum().sum()), "in", int((dem < 0).any(axis=1).sum()), "SKUs")
print("SKUs with zero total demand:", int((dem.sum(axis=1) == 0).sum()))

# %% 3. Cleaning
dem_clean = dem.clip(lower=0)                                   # returns are not demand
master["supplier"] = master["supplier"].fillna("UNKNOWN")
master["lead_time_std_days"] = master.groupby("category")["lead_time_std_days"].transform(lambda s: s.fillna(s.median()))
# also fall back to 15% of mean lead time if whole category missing
master["lead_time_std_days"] = master["lead_time_std_days"].fillna(master["lead_time_days"]*0.15)
master = master.set_index("sku_id")
assert master.isna().sum().sum() == 0

# %% 4. Per-SKU demand statistics
s = pd.DataFrame({"mean_wk": dem_clean.mean(axis=1), "std_wk": dem_clean.std(axis=1),
                  "median_wk": dem_clean.median(axis=1), "max_wk": dem_clean.max(axis=1),
                  "zero_weeks_%": (dem_clean == 0).mean(axis=1)*100,
                  "skew": dem_clean.skew(axis=1)})
s["cv"] = s.std_wk / s.mean_wk
s["annual_units"] = s.mean_wk * 52
df = master.join(s)
df["annual_cost_value"] = df.annual_units * df.unit_cost
df["annual_revenue"] = df.annual_units * df.unit_price
df["inv_value_on_hand"] = df.on_hand_units * df.unit_cost
print(df[["mean_wk","std_wk","cv","zero_weeks_%","annual_units","annual_cost_value"]].describe().round(2).T)

# %% 5. Category overview
cat = df.groupby("category").agg(skus=("unit_cost","size"), annual_units=("annual_units","sum"),
        annual_value=("annual_cost_value","sum"), avg_cv=("cv","mean"), avg_lead=("lead_time_days","mean"),
        zero_wk_pct=("zero_weeks_%","mean")).round(2)
cat["value_share_%"] = (cat.annual_value / cat.annual_value.sum()*100).round(1)
print(cat.sort_values("annual_value", ascending=False))
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
cat.skus.sort_values().plot.barh(ax=ax[0], color="#2E75B6"); ax[0].set_title("SKU count by category")
cat.annual_value.sort_values().div(1e6).plot.barh(ax=ax[1], color="#C55A11"); ax[1].set_title("Annual consumption value (M)")
sns.boxplot(data=df, x="category", y="cv", ax=ax[2], palette="Set2"); ax[2].set_title("Demand CV by category")
ax[2].tick_params(axis="x", rotation=40); save("01_category_overview")

# %% 6. Demand distribution & intermittency
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
sns.histplot(np.log10(df.mean_wk.clip(lower=0.1)), bins=40, ax=ax[0], color="#2E75B6"); ax[0].set_xlabel("log10(mean weekly demand)"); ax[0].set_title("Volume is heavily right-skewed")
sns.histplot(df.cv, bins=40, ax=ax[1], color="#548235"); ax[1].set_title("Distribution of demand CV"); ax[1].set_xlabel("CV (std/mean)")
sns.scatterplot(data=df, x="mean_wk", y="cv", hue="category", s=14, ax=ax[2], alpha=.7); ax[2].set_xscale("log"); ax[2].set_title("Mean demand vs variability")
save("02_demand_distribution")

# %% 7. ABC (value) x XYZ (variability) classification
d = df.sort_values("annual_cost_value", ascending=False).copy()
d["cum_%"] = d.annual_cost_value.cumsum() / d.annual_cost_value.sum() * 100
d["ABC"] = np.where(d["cum_%"] <= 80, "A", np.where(d["cum_%"] <= 95, "B", "C"))
d["XYZ"] = pd.cut(d.cv, [-np.inf, 0.5, 1.0, np.inf], labels=["X", "Y", "Z"])
df = df.join(d[["cum_%", "ABC", "XYZ"]])
abc = df.groupby("ABC").agg(skus=("cv","size"), value=("annual_cost_value","sum"), inv_value=("inv_value_on_hand","sum"))
abc["sku_%"] = abc.skus/abc.skus.sum()*100; abc["value_%"] = abc.value/abc.value.sum()*100; abc["on_hand_value_%"] = abc.inv_value/abc.inv_value.sum()*100
print(abc.round(1)); print(pd.crosstab(df.ABC, df.XYZ, margins=True))
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
x = np.arange(1, len(d)+1)/len(d)*100
ax[0].plot(x, d["cum_%"].values, color="#1F3864", lw=2); ax[0].axhline(80, ls="--", c="r"); ax[0].axhline(95, ls="--", c="orange")
ax[0].set(xlabel="% of SKUs (ranked)", ylabel="Cumulative % of annual consumption value", title="Pareto / ABC curve")
sns.heatmap(pd.crosstab(df.ABC, df.XYZ), annot=True, fmt="d", cmap="Blues", ax=ax[1]); ax[1].set_title("ABC-XYZ matrix (SKU count)")
save("03_abc_xyz")

# Lorenz curve & Gini of inventory value concentration
v = np.sort(df.inv_value_on_hand.values); lor = np.cumsum(v)/v.sum(); gini = 1 - 2*np.trapezoid(lor, dx=1/len(v))
plt.figure(figsize=(5.5, 5)); plt.plot(np.linspace(0,1,len(v)), lor, label=f"On-hand value (Gini={gini:.2f})"); plt.plot([0,1],[0,1],"k--")
plt.title("Inventory value concentration (Lorenz)"); plt.legend(); save("04_lorenz")
print(f"Gini of on-hand inventory value: {gini:.3f}")

# %% 8. Time series & seasonality
tot = dem_clean.sum()
cat_ts = dem_clean.join(master.category).groupby("category").sum().T; cat_ts.index = pd.to_datetime(cat_ts.index)
fig, ax = plt.subplots(2, 1, figsize=(14, 8))
tot.plot(ax=ax[0], color="#1F3864"); ax[0].set_title("Total weekly units (all SKUs)")
(cat_ts / cat_ts.mean()).rolling(4).mean().plot(ax=ax[1]); ax[1].set_title("Category demand index (4-wk MA, 1.0 = category mean)")
ax[1].legend(ncol=4, fontsize=8); save("05_time_series")
month = (cat_ts.groupby(cat_ts.index.month).mean() / cat_ts.mean())
plt.figure(figsize=(9, 5)); sns.heatmap(month.T, cmap="RdYlGn", center=1, annot=True, fmt=".2f"); plt.title("Seasonality index by month x category"); plt.xlabel("Month"); save("06_seasonality_heatmap")

# Autocorrelation of total demand (lag-52 seasonal signal)
t = tot.values - tot.values.mean(); ac = np.correlate(t, t, "full")[len(t)-1:]/ (t @ t)
plt.figure(figsize=(9, 3.5)); plt.bar(range(60), ac[:60]); plt.title("Autocorrelation of total weekly demand"); plt.xlabel("lag (weeks)"); save("07_acf")

# %% 9. Distribution fitting - which demand model fits? (matters for safety-stock formula)
rng = np.random.default_rng(0); sample = rng.choice(df.index, 400, replace=False)
res = []
for k in sample:
    x = dem_clean.loc[k].values.astype(float)
    if x.std() == 0: continue
    sw = stats.shapiro(x).pvalue
    shape, loc, scale = stats.gamma.fit(x[x>0], floc=0) if (x>0).sum() > 20 else (np.nan,)*3
    ks_n = stats.kstest(x, stats.norm(x.mean(), x.std()).cdf).statistic
    ks_g = stats.kstest(x[x>0], stats.gamma(shape, 0, scale).cdf).statistic if not np.isnan(shape) else np.nan
    res.append((k, sw, ks_n, ks_g))
fit = pd.DataFrame(res, columns=["sku","shapiro_p","ks_normal","ks_gamma"]).set_index("sku").join(df[["ABC","cv"]])
print(f"Normal not rejected (Shapiro p>0.05): {(fit.shapiro_p > .05).mean()*100:.1f}% of sampled SKUs")
print(fit.groupby("ABC").apply(lambda g: pd.Series({"normal_ok_%": (g.shapiro_p>.05).mean()*100, "n": len(g)})).round(1))
plt.figure(figsize=(7,4.5)); sns.histplot(fit.shapiro_p, bins=30); plt.axvline(.05, c="r", ls="--"); plt.title("Shapiro-Wilk p-values (400 SKUs)"); save("08_normality")

# %% 10. Lead-time analysis
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
sns.boxplot(data=df, x="category", y="lead_time_days", ax=ax[0], palette="Set3"); ax[0].tick_params(axis="x", rotation=40); ax[0].set_title("Lead time by category")
sns.scatterplot(data=df, x="lead_time_days", y="lead_time_std_days", hue="category", s=12, ax=ax[1], legend=False); ax[1].set_title("Lead-time mean vs std")
df.groupby("supplier").lead_time_days.mean().sort_values().plot(ax=ax[2], color="#7030A0"); ax[2].set_title("Avg lead time by supplier")
save("09_lead_time")

# %% 11. Correlations
cols = ["mean_wk","cv","unit_cost","lead_time_days","lead_time_std_days","order_cost","holding_cost_rate","annual_cost_value","on_hand_units"]
plt.figure(figsize=(8,6.5)); sns.heatmap(df[cols].corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm", center=0); plt.title("Spearman correlation"); save("10_correlation")

# %% 12. Baseline inventory policies (preview of model inputs)
TARGET = {"A": 0.98, "B": 0.965, "C": 0.95}
df["svc"] = df.ABC.map(TARGET); df["z"] = stats.norm.ppf(df.svc)
D = df.annual_units; K = df.order_cost; h = df.holding_cost_rate * df.unit_cost
df["EOQ"] = np.sqrt(2*D*K/h)
df["Q"] = np.maximum(df.EOQ, df.min_order_qty).round().clip(lower=1)
L = df.lead_time_days/7; sL = df.lead_time_std_days/7
mu_d, sd_d = df.mean_wk, df.std_wk
mu_L = mu_d*L; sd_L = np.sqrt(L*sd_d**2 + (mu_d*sL)**2)          # demand + lead-time uncertainty
df["safety_stock_sQ"] = df.z*sd_L; df["s_reorder_point"] = mu_L + df.safety_stock_sQ
R = df.review_period_days.replace(0, 7)/7                          # default weekly review if (s,Q)
mu_RL = mu_d*(R+L); sd_RL = np.sqrt((R+L)*sd_d**2 + (mu_d*sL)**2)
df["safety_stock_RS"] = df.z*sd_RL; df["S_order_up_to"] = mu_RL + df.safety_stock_RS
df["ss_value_sQ"] = df.safety_stock_sQ * df.unit_cost
print(df.groupby("ABC")[["EOQ","safety_stock_sQ","s_reorder_point","safety_stock_RS","S_order_up_to"]].median().round(1))
print("Total safety-stock value, (s,Q):", f"{df.ss_value_sQ.sum():,.0f}", "| (R,S):", f"{(df.safety_stock_RS*df.unit_cost).sum():,.0f}")

# Current stock position vs reorder point
df["cover_weeks"] = df.on_hand_units / df.mean_wk.replace(0, np.nan)
df["status"] = np.select([df.on_hand_units < df.mean_wk*L, df.on_hand_units < df.s_reorder_point, df.on_hand_units > df.s_reorder_point + df.Q*1.5],
                         ["Stock-out risk", "At/below reorder point", "Overstocked"], "Healthy")
print(df.status.value_counts()); print(pd.crosstab(df.ABC, df.status, normalize="index").round(3)*100)

fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
sns.countplot(data=df, x="ABC", hue="status", order=list("ABC"), ax=ax[0]); ax[0].set_title("Current stock status by ABC class")
sns.boxplot(data=df, x="category", y="safety_stock_sQ", showfliers=False, ax=ax[1]); ax[1].set_yscale("symlog"); ax[1].tick_params(axis="x", rotation=40); ax[1].set_title("(s,Q) safety stock by category")
sns.scatterplot(data=df, x="cv", y=df.safety_stock_sQ/df.mean_wk.replace(0,np.nan), hue="ABC", s=12, ax=ax[2]); ax[2].set_title("Safety stock in weeks of demand vs CV"); ax[2].set_ylabel("SS / weekly mean")
save("11_policy_preview")

# %% 13. Service level vs safety-stock investment (trade-off curve)
levels = np.arange(0.90, 0.9951, 0.005)
cost = [(stats.norm.ppf(p)*sd_L*df.unit_cost).sum() for p in levels]
plt.figure(figsize=(7.5,4.5)); plt.plot(levels*100, np.array(cost)/1e6, marker="o", color="#C00000")
for p in (0.95, 0.98): plt.axvline(p*100, ls="--", c="grey")
plt.xlabel("Cycle service level (%)"); plt.ylabel("Safety-stock investment (M)"); plt.title("Diminishing returns of higher service levels"); save("12_service_tradeoff")
c95, c98 = (stats.norm.ppf(.95)*sd_L*df.unit_cost).sum(), (stats.norm.ppf(.98)*sd_L*df.unit_cost).sum()
print(f"Moving 95% -> 98% costs +{(c98/c95-1)*100:.1f}% safety-stock value")

# %% 14. Export results
df.reset_index().to_csv(f"{OUT}/sku_enriched_policy_preview.csv", index=False)
with pd.ExcelWriter(f"{OUT}/eda_summary_tables.xlsx") as w:
    cat.to_excel(w, sheet_name="Category"); abc.round(2).to_excel(w, sheet_name="ABC"); pd.crosstab(df.ABC, df.XYZ).to_excel(w, sheet_name="ABC_XYZ")
    df.status.value_counts().to_frame().to_excel(w, sheet_name="Stock_Status"); df.describe().T.round(2).to_excel(w, sheet_name="Describe")
print("Done. Outputs in", OUT)
