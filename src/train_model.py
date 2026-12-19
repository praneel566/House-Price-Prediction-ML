
import pandas as pd
import numpy as np
import joblib
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("dataset/house_data.csv")

# 2. Extract bedroom count
df["bedrooms"] = pd.to_numeric(
    df["bedrooms"].astype(str).str.extract(r"(\d+)", expand=False),
    errors="coerce"
)

# 3. Extract property type
df["property_type"] = (
    df["bedrooms"].astype(str)  # temporary placeholder
)

original = pd.read_csv("dataset/house_data.csv")

df["property_type"] = original["bedrooms"].astype(str).str.replace(
    r"^\s*\d+\s*BHK\s*", "", regex=True
)

df.loc[
    original["bedrooms"].astype(str).str.contains("Studio Apartment", case=False),
    "property_type"
] = "Studio Apartment"

# 4. Remove plots and invalid records
df = df.dropna(subset=["bedrooms", "location", "area", "price"])

df = df[
    (df["area"] > 0) &
    (df["price"] > 0) &
    (df["property_type"] != "Residential Plot")
].copy()

df["bedrooms"] = df["bedrooms"].astype(int)

# Save cleaned dataset
os.makedirs("dataset", exist_ok=True)
os.makedirs("models", exist_ok=True)

df.to_csv("dataset/cleaned_house_data.csv", index=False)

print("Cleaned records:", len(df))
print("Property types:")
print(df["property_type"].value_counts())

# 5. Select features and target
X = df[["bedrooms", "property_type", "location", "area"]]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Preprocessing
numeric_features = ["bedrooms", "area"]
categorical_features = ["property_type", "location"]

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)

# 7. Compare models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

results = {}
trained_models = {}

for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", algorithm)
    ])

    model = TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1
    )

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = np.maximum(model.predict(X_test), 0)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results[name] = {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2 Score": float(r2)
    }

    trained_models[name] = model

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

# 8. Select best model using RMSE
best_name = min(results, key=lambda name: results[name]["RMSE"])
best_model = trained_models[best_name]

joblib.dump(best_model, "models/house_price_model.pkl")

# 9. Save metrics
output = {
    "Best Model": best_name,
    "Models": results
}

with open("models/model_metrics.json", "w") as file:
    json.dump(output, file, indent=4)

# 10. Save predictions for dashboard chart
best_predictions = np.maximum(best_model.predict(X_test), 0)

prediction_data = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": best_predictions
})

prediction_data.to_csv(
    "dataset/test_predictions.csv",
    index=False
)

print("\n------------------------------")
print("MODEL TRAINING COMPLETED!")
print("Best Model:", best_name)
print("Best RMSE:", round(results[best_name]["RMSE"], 2))
print("Best R2:", round(results[best_name]["R2 Score"], 4))
print("------------------------------")
