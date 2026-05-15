import pandas as pd

# Load merged dataset
df = pd.read_csv("merged_data.csv")

# =========================
# Purchase count
# =========================

purchase_count = (
    df.groupby(["user_id", "product_id"])
    .size()
    .reset_index(name="purchase_count")
)

# =========================
# Average cart position
# =========================

avg_cart_position = (
    df.groupby(["user_id", "product_id"])["add_to_cart_order"]
    .mean()
    .reset_index(name="avg_cart_position")
)

# =========================
# Average days between orders
# =========================

avg_days_between = (
    df.groupby(["user_id", "product_id"])["days_since_prior_order"]
    .mean()
    .reset_index(name="avg_days_between_orders")
)

# =========================
# Reorder target
# =========================

target = (
    df.groupby(["user_id", "product_id"])["reordered"]
    .max()
    .reset_index()
)

# =========================
# Merge features
# =========================

features = purchase_count.merge(
    avg_cart_position,
    on=["user_id", "product_id"]
)

features = features.merge(
    avg_days_between,
    on=["user_id", "product_id"]
)

features = features.merge(
    target,
    on=["user_id", "product_id"]
)

print(features.head())

# Save processed dataset
features.to_csv("processed_data.csv", index=False)

print("\nFeature engineering complete!")