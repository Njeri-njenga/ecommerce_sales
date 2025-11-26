#!/usr/bin/env python
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
import matplotlib.pyplot as plt
import os

BASE = os.path.dirname(__file__) if os.path.dirname(__file__) else "."

customers = pd.read_csv(os.path.join(BASE, "data", "customers.csv"), parse_dates=["signup_date"])
products = pd.read_csv(os.path.join(BASE, "data", "products.csv"))
sales = pd.read_csv(os.path.join(BASE, "data", "sales.csv"), parse_dates=["order_date"])

# Cleaning
sales = sales.drop_duplicates(subset=["order_id","customer_id","product_id","order_date"])
sales["unit_price"] = sales["unit_price"].fillna(sales.groupby("product_id")["unit_price"].transform("median"))
q_hi = sales["quantity"].quantile(0.99)
sales.loc[sales["quantity"]>q_hi, "quantity"] = q_hi.round().astype(int)

# Merge
df = sales.merge(customers, on="customer_id", how="left").merge(products, on="product_id", how="left")

# Feature engineering
df["order_date"] = pd.to_datetime(df["order_date"])
df["revenue"] = df["quantity"] * df["unit_price"]

daily = df.groupby("order_date").agg(
    total_qty=("quantity","sum"),
    total_rev=("revenue","sum"),
    avg_price=("unit_price","mean"),
).reset_index()

for lag in [1,7,14]:
    daily[f"lag_rev_{lag}"] = daily["total_rev"].shift(lag)
daily["dow"] = daily["order_date"].dt.weekday
daily["month"] = daily["order_date"].dt.month
daily = daily.dropna()

train = daily.iloc[:-30].copy()
test = daily.iloc[-30:].copy()

X_cols = ["avg_price","lag_rev_1","lag_rev_7","lag_rev_14","dow","month"]
y_col = "total_rev"

categorical = ["dow","month"]

pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
], remainder="passthrough")

pipe = Pipeline([("pre", pre), ("gb", GradientBoostingRegressor(random_state=42))])
pipe.fit(train[X_cols], train[y_col])

preds = pipe.predict(test[X_cols])
mae = mean_absolute_error(test[y_col], preds)
# Use np.sqrt(MSE) for RMSE for compatibility with older scikit-learn versions
rmse = np.sqrt(mean_squared_error(test[y_col], preds))
print(f"MAE: {mae:.2f} | RMSE: {rmse:.2f}")

tscv = TimeSeriesSplit(n_splits=5)
cv_scores = -cross_val_score(pipe, daily[X_cols], daily[y_col], cv=tscv, scoring="neg_mean_absolute_error")
print("CV MAE (mean ± std):", round(cv_scores.mean(),2), "±", round(cv_scores.std(),2))

plt.figure()
plt.plot(test["order_date"], test[y_col], label="Actual")
plt.plot(test["order_date"], preds, label="Predicted")
plt.title("Daily Revenue: Actual vs Predicted")
plt.xlabel("Date"); plt.ylabel("Revenue"); plt.legend()
fig_path = os.path.join(BASE, "figures", "actual_vs_predicted.png")
os.makedirs(os.path.dirname(fig_path), exist_ok=True)
plt.savefig(fig_path, bbox_inches="tight")

# Ensure output directories exist
integrated_dir = os.path.join(BASE, "integrated")
os.makedirs(integrated_dir, exist_ok=True)

# Save outputs
df.to_csv(os.path.join(integrated_dir, "integrated_dataset.csv"), index=False)
try:
    import joblib
    joblib.dump(pipe, os.path.join(integrated_dir, "sales_model.joblib"))
except Exception as e:
    print("Model not saved (joblib missing or other error):", e)
