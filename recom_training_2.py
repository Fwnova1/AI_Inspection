import pandas as pd
import joblib

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# =========================
# LOAD DATA
# =========================

df = pd.read_csv("advanced_processed_data.csv")

# =========================
# FEATURES
# =========================

X = df[
    [
        "avg_cart_position",
        "avg_days_between_orders",
        "product_popularity",
        "user_total_orders"
    ]
]

# =========================
# TARGET
# =========================

y = df["reordered"]

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# MODEL
# =========================

model = XGBClassifier(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)

# =========================
# TRAIN
# =========================

model.fit(X_train, y_train)

# =========================
# EVALUATE
# =========================

preds = model.predict(X_test)

print(classification_report(y_test, preds))

# =========================
# SAVE MODEL
# =========================

joblib.dump(model, "recommendation_model1.pkl")

print("\nModel saved as recommendation_model.pkl")