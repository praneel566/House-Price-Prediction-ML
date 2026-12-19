
import pandas as pd
import joblib
import json

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load testing data
X_test = pd.read_csv("dataset/X_test.csv")
y_test = pd.read_csv("dataset/y_test.csv").squeeze()

# Load trained models
models = {
    "Linear Regression": joblib.load("models/linear_model.pkl"),
    "Random Forest": joblib.load("models/house_price_model.pkl")
}

results = {}

for name, model in models.items():

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, predictions)

    results[name] = {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2 Score": float(r2)
    }

    print("\n", name)
    print("MAE:", round(mae, 2))
    print("MSE:", round(mse, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

# Save evaluation results
with open("models/model_metrics.json", "w") as file:
    json.dump(results, file, indent=4)

print("\nMODEL EVALUATION COMPLETED!")
