"""Banking Transaction Monitoring System - reproducible analysis.

Run from project root:  python python/analysis.py

Dataset is synthetic; risk_flag is a simple rule-based demonstration, not a fraud model.

What this script does
  1. Data-quality report (duplicates, nulls, bad amounts, orphan customers, status values)
  2. Core summaries: monthly (with month-over-month growth), channel, status, customer
  3. Risk review: flag rule validation, flag rate by channel, channel x month heat map
  4. Customer-level checks: amounts above 3x the customer's own average, velocity (3+ in 24h)
  5. Dimension views: city, customer segment, merchant category
  6. Writes processed CSVs to data/processed and charts to reports/charts
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
CHARTS = ROOT / "reports" / "charts"
OUT.mkdir(parents=True, exist_ok=True)
CHARTS.mkdir(parents=True, exist_ok=True)

OUTLIER_MULTIPLIER = 3      # amount > 3x the customer's own average
VELOCITY_WINDOW_HOURS = 24  # look-ahead window for velocity check
VELOCITY_MIN_TXNS = 3       # transactions (including the first) inside the window

customers = pd.read_csv(DATA / "customers.csv", parse_dates=["account_open_date"])
raw = pd.read_csv(DATA / "transactions.csv", parse_dates=["transaction_date"])


# ---------------------------------------------------------------------------
# 1. Data-quality report (run on the raw file BEFORE cleaning)
# ---------------------------------------------------------------------------
amount_numeric = pd.to_numeric(raw["amount"], errors="coerce")
quality = pd.DataFrame(
    [
        ("raw transaction rows", len(raw)),
        ("duplicate transaction_id", int(raw["transaction_id"].duplicated().sum())),
        ("rows with any null", int(raw.isna().any(axis=1).sum())),
        ("non-numeric amount", int(amount_numeric.isna().sum() - raw["amount"].isna().sum())),
        ("amount <= 0", int((amount_numeric <= 0).sum())),
        ("customer_id not in customers table", int((~raw["customer_id"].isin(customers["customer_id"])).sum())),
        ("duplicate customer_id in customers", int(customers["customer_id"].duplicated().sum())),
        ("distinct status values", raw["status"].nunique()),
    ],
    columns=["check", "result"],
)
quality.to_csv(OUT / "data_quality_report.csv", index=False)

# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
tx = raw.drop_duplicates(subset=["transaction_id"]).copy()
tx["amount"] = pd.to_numeric(tx["amount"], errors="coerce")
tx = tx.dropna(subset=["transaction_id", "customer_id", "amount", "transaction_date"])
tx = tx[tx["amount"] > 0]
tx["month"] = tx["transaction_date"].dt.to_period("M").astype(str)
tx["is_success"] = tx["status"].eq("Success")
tx = tx.merge(
    customers[["customer_id", "city", "customer_segment"]], on="customer_id", how="left"
)

success = tx[tx["is_success"]].copy()
all_months = sorted(tx["month"].unique())

# ---------------------------------------------------------------------------
# 2. Core summaries
# ---------------------------------------------------------------------------
monthly = success.groupby("month", as_index=False).agg(
    transaction_count=("transaction_id", "count"),
    transaction_value=("amount", "sum"),
    average_transaction_value=("amount", "mean"),
)
monthly["mom_growth_pct"] = (monthly["transaction_value"].pct_change() * 100).round(2)
monthly.to_csv(OUT / "monthly_transaction_summary.csv", index=False)

channel = (
    success.groupby("channel", as_index=False)
    .agg(
        transaction_count=("transaction_id", "count"),
        transaction_value=("amount", "sum"),
        average_transaction_value=("amount", "mean"),
    )
    .sort_values("transaction_value", ascending=False)
)
channel.to_csv(OUT / "channel_summary.csv", index=False)

status = (
    tx.groupby("status", as_index=False)
    .agg(transaction_count=("transaction_id", "count"), total_amount=("amount", "sum"))
    .sort_values("transaction_count", ascending=False)
)
status["share_pct"] = (100 * status["transaction_count"] / status["transaction_count"].sum()).round(2)
status.to_csv(OUT / "status_summary.csv", index=False)

customer = success.groupby("customer_id", as_index=False).agg(
    transaction_count=("transaction_id", "count"),
    total_transaction_value=("amount", "sum"),
    average_transaction_value=("amount", "mean"),
)
customer.to_csv(OUT / "customer_summary.csv", index=False)

# ---------------------------------------------------------------------------
# 3. Risk review
# ---------------------------------------------------------------------------
risk = tx.groupby("risk_flag", as_index=False).agg(
    transaction_count=("transaction_id", "count"), total_amount=("amount", "sum")
)
risk.to_csv(OUT / "risk_flag_summary.csv", index=False)

flagged = tx[tx["risk_flag"].eq(1)]
unflagged = tx[tx["risk_flag"].eq(0)]
flag_min = flagged["amount"].min()
unflag_max = unflagged["amount"].max()
pure_amount_rule = bool((tx["amount"] >= flag_min).eq(tx["risk_flag"].eq(1)).all())

risk_by_channel = tx.groupby("channel", as_index=False).agg(
    transactions=("transaction_id", "count"),
    flagged=("risk_flag", "sum"),
    flagged_value=("amount", lambda s: s[tx.loc[s.index, "risk_flag"].eq(1)].sum()),
    non_success=("is_success", lambda s: int((~s).sum())),
)
risk_by_channel["flag_rate_pct"] = (100 * risk_by_channel["flagged"] / risk_by_channel["transactions"]).round(2)
risk_by_channel["non_success_rate_pct"] = (
    100 * risk_by_channel["non_success"] / risk_by_channel["transactions"]
).round(2)
risk_by_channel = risk_by_channel.sort_values("flag_rate_pct", ascending=False)
risk_by_channel.to_csv(OUT / "risk_by_channel.csv", index=False)

heat = (
    flagged.pivot_table(index="channel", columns="month", values="transaction_id", aggfunc="count", fill_value=0)
    .reindex(columns=all_months, fill_value=0)
)
heat.to_csv(OUT / "flagged_channel_month.csv")

# ---------------------------------------------------------------------------
# 4. Customer-level checks
# ---------------------------------------------------------------------------
cust_avg = success.groupby("customer_id")["amount"].mean().rename("customer_avg_amount")
outliers = success.merge(cust_avg, on="customer_id")
outliers = outliers[outliers["amount"] > OUTLIER_MULTIPLIER * outliers["customer_avg_amount"]].copy()
outliers["times_customer_avg"] = (outliers["amount"] / outliers["customer_avg_amount"]).round(2)
outliers = outliers[
    ["transaction_id", "customer_id", "transaction_date", "channel", "amount",
     "customer_avg_amount", "times_customer_avg", "risk_flag"]
].sort_values("times_customer_avg", ascending=False)
outliers.to_csv(OUT / "customer_outlier_transactions.csv", index=False)

# Velocity: a transaction is an alert if the same customer has >= VELOCITY_MIN_TXNS
# transactions (itself included) in the next VELOCITY_WINDOW_HOURS hours. All statuses.
window = np.timedelta64(VELOCITY_WINDOW_HOURS, "h")
velocity_parts = []
for cust_id, grp in tx.sort_values("transaction_date").groupby("customer_id"):
    times = grp["transaction_date"].to_numpy()
    end_idx = np.searchsorted(times, times + window, side="right")
    counts = end_idx - np.arange(len(times))
    hit = counts >= VELOCITY_MIN_TXNS
    if hit.any():
        part = grp.loc[hit, ["transaction_id", "customer_id", "transaction_date", "channel", "amount"]].copy()
        part["txns_in_window"] = counts[hit]
        velocity_parts.append(part)
velocity = (
    pd.concat(velocity_parts)
    if velocity_parts
    else pd.DataFrame(columns=["transaction_id", "customer_id", "transaction_date", "channel", "amount", "txns_in_window"])
)
velocity.to_csv(OUT / "velocity_alerts.csv", index=False)

# ---------------------------------------------------------------------------
# 5. Dimension views (successful transactions)
# ---------------------------------------------------------------------------
def dimension_summary(col):
    return (
        success.groupby(col, as_index=False)
        .agg(
            transaction_count=("transaction_id", "count"),
            transaction_value=("amount", "sum"),
            average_transaction_value=("amount", "mean"),
        )
        .sort_values("transaction_value", ascending=False)
    )

city = dimension_summary("city")
segment = dimension_summary("customer_segment")
merchant = dimension_summary("merchant_category")
city.to_csv(OUT / "city_summary.csv", index=False)
segment.to_csv(OUT / "segment_summary.csv", index=False)
merchant.to_csv(OUT / "merchant_category_summary.csv", index=False)

# ---------------------------------------------------------------------------
# 6. Charts
# ---------------------------------------------------------------------------
plt.figure(figsize=(10, 5))
plt.plot(monthly["month"], monthly["transaction_value"], marker="o")
plt.title("Monthly Successful Transaction Value")
plt.xlabel("Month"); plt.ylabel("Transaction value")
plt.xticks(rotation=45); plt.tight_layout()
plt.savefig(CHARTS / "monthly_transaction_trend.png", dpi=160); plt.close()

plt.figure(figsize=(8, 5))
plt.bar(channel["channel"], channel["transaction_value"])
plt.title("Successful Transaction Value by Channel")
plt.xlabel("Channel"); plt.ylabel("Transaction value")
plt.xticks(rotation=20); plt.tight_layout()
plt.savefig(CHARTS / "channel_transaction_value.png", dpi=160); plt.close()

plt.figure(figsize=(8, 5))
plt.bar(risk_by_channel["channel"], risk_by_channel["flag_rate_pct"], color="#c0392b")
plt.title("Rule-Flagged Transactions by Channel (% of channel transactions)")
plt.xlabel("Channel"); plt.ylabel("Flag rate (%)")
plt.xticks(rotation=20); plt.tight_layout()
plt.savefig(CHARTS / "flag_rate_by_channel.png", dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(11, 4.5))
im = ax.imshow(heat.values, aspect="auto", cmap="Reds")
ax.set_xticks(range(len(heat.columns))); ax.set_xticklabels(heat.columns, rotation=45, ha="right")
ax.set_yticks(range(len(heat.index))); ax.set_yticklabels(heat.index)
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        cell = int(heat.values[i, j])
        ax.text(j, i, cell, ha="center", va="center", fontsize=8,
                color="white" if cell > heat.values.max() / 2 else "black")
ax.set_title("Rule-Flagged Transactions: Channel x Month")
fig.colorbar(im, ax=ax, label="Flagged transactions")
fig.tight_layout()
fig.savefig(CHARTS / "risk_heatmap_channel_month.png", dpi=160); plt.close(fig)

plt.figure(figsize=(9, 5))
plt.bar(city["city"], city["transaction_value"], color="#2e86c1")
plt.title("Successful Transaction Value by City")
plt.xlabel("City"); plt.ylabel("Transaction value")
plt.xticks(rotation=30); plt.tight_layout()
plt.savefig(CHARTS / "city_transaction_value.png", dpi=160); plt.close()

plt.figure(figsize=(9, 5))
plt.barh(merchant["merchant_category"][::-1], merchant["transaction_value"][::-1], color="#28b463")
plt.title("Successful Transaction Value by Merchant Category")
plt.xlabel("Transaction value")
plt.tight_layout()
plt.savefig(CHARTS / "merchant_category_value.png", dpi=160); plt.close()

# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------
total_value = tx["amount"].sum()
print("=== DATA QUALITY ===")
print(quality.to_string(index=False))
print("\n=== OVERVIEW ===")
print(f"Customers: {len(customers):,}")
print(f"Transactions after cleaning: {len(tx):,}")
print(f"Successful transactions: {len(success):,} ({100 * len(success) / len(tx):.2f}%)")
print(f"Failed: {int(tx['status'].eq('Failed').sum()):,} | Reversed: {int(tx['status'].eq('Reversed').sum()):,}")
print(f"Total value (all statuses): {total_value:,.2f}")
print("\n=== RISK REVIEW ===")
print(f"Rule-flagged transactions: {len(flagged):,} ({100 * len(flagged) / len(tx):.2f}% of transactions)")
print(f"Flagged value: {flagged['amount'].sum():,.2f} ({100 * flagged['amount'].sum() / total_value:.1f}% of total value)")
print(f"Smallest flagged amount: {flag_min:,.2f} | largest unflagged amount: {unflag_max:,.2f}")
print(f"risk_flag matches a pure amount threshold: {pure_amount_rule}")
print(f"Successful transactions above {OUTLIER_MULTIPLIER}x customer average: {len(outliers):,} "
      f"(of which not rule-flagged: {int(outliers['risk_flag'].eq(0).sum()):,})")
print(f"Velocity alerts ({VELOCITY_MIN_TXNS}+ txns within {VELOCITY_WINDOW_HOURS}h): {len(velocity):,}")
print("\nProcessed CSVs and charts saved.")
