import pandas as pd

# Load files
orders = pd.read_csv("recom/orders.csv")
products = pd.read_csv("recom/products.csv")
train = pd.read_csv("recom/order_products__train.csv")

# Merge orders + train
df = train.merge(orders, on="order_id")

# Merge products
df = df.merge(products, on="product_id")

# Show sample
print(df.head())

print(df.columns)

# Save merged dataset
df.to_csv("merged_data.csv", index=False)

print("\nMerged dataset saved as merged_data.csv")