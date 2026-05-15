from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pandas as pd

# =========================
# Load processed data
# =========================

df = pd.read_csv("processed_data.csv")

# Fill missing values
df = df.fillna(0)

# =========================
# Features
# =========================

X = df[
    [
        "purchase_count",
        "avg_cart_position",
        "avg_days_between_orders"
    ]
]

# =========================
# Target
# =========================

y = df["reordered"]

# =========================
# Train-test split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# Create model
# =========================

model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    eval_metric="logloss"
)

# =========================
# Train model
# =========================

model.fit(X_train, y_train)

# =========================
# Predict
# =========================

preds = model.predict(X_test)

# =========================
# Evaluation
# =========================

print(classification_report(y_test, preds))