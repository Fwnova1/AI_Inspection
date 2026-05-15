import pandas as pd

# =========================
# LOAD DATA
# =========================

try:
    df = pd.read_csv("merged_data.csv")
except UnicodeDecodeError:
    df = pd.read_csv("merged_data.csv", encoding="latin1")
orders = pd.read_csv("recom/orders.csv", usecols=["order_id", "order_number"])

# Ensure order_number comes from source-of-truth orders table.
df = df.drop(columns=["order_number"], errors="ignore").merge(
    orders,
    on="order_id",
    how="left",
)

# =========================
# USER-PRODUCT PURCHASE COUNT
# =========================

purchase_count = (
    df.groupby(["user_id", "product_id"])
    .size()
    .reset_index(name="purchase_count")
)

# =========================
# REORDER RATIO
# =========================

reorder_ratio = (
    df.groupby(["user_id", "product_id"])["reordered"]
    .mean()
    .reset_index(name="reorder_ratio")
)

# =========================
# AVERAGE CART POSITION
# =========================

avg_cart_position = (
    df.groupby(["user_id", "product_id"])["add_to_cart_order"]
    .mean()
    .reset_index(name="avg_cart_position")
)

# =========================
# AVERAGE DAYS BETWEEN ORDERS
# =========================

avg_days_between = (
    df.groupby(["user_id", "product_id"])["days_since_prior_order"]
    .mean()
    .reset_index(name="avg_days_between_orders")
)

# =========================
# ORDER NUMBER FEATURES
# =========================

avg_order_number = (
    df.groupby(["user_id", "product_id"])["order_number"]
    .mean()
    .reset_index(name="avg_order_number")
)

latest_order_number = (
    df.groupby(["user_id", "product_id"])["order_number"]
    .max()
    .reset_index(name="latest_order_number")
)

# =========================
# PRODUCT POPULARITY
# =========================

product_popularity = (
    df.groupby("product_id")
    .size()
    .reset_index(name="product_popularity")
)

# =========================
# USER TOTAL ITEMS ORDERED
# =========================

user_total_orders = (
    df.groupby("user_id")["product_id"]
    .count()
    .reset_index(name="user_total_orders")
)

# =========================
# TARGET
# =========================

target = (
    df.groupby(["user_id", "product_id"])["reordered"]
    .max()
    .reset_index()
)

# =========================
# MERGE EVERYTHING
# =========================

features = purchase_count.merge(
    reorder_ratio,
    on=["user_id", "product_id"]
)

features = features.merge(
    avg_cart_position,
    on=["user_id", "product_id"]
)

features = features.merge(
    avg_days_between,
    on=["user_id", "product_id"]
)

features = features.merge(
    avg_order_number,
    on=["user_id", "product_id"]
)

features = features.merge(
    latest_order_number,
    on=["user_id", "product_id"]
)

features = features.merge(
    product_popularity,
    on="product_id"
)

features = features.merge(
    user_total_orders,
    on="user_id"
)

features = features.merge(
    target,
    on=["user_id", "product_id"]
)

# =========================
# CLEAN MISSING VALUES
# =========================

features = features.fillna(0)

# =========================
# SAVE
# =========================

features.to_csv("advanced_processed_data.csv", index=False)

print(features.head())

print("\nAdvanced feature engineering complete!")
