
import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("dataset/house_data.csv")

# Remove unnecessary column
df = df.drop(columns=["index"])

# Extract bedroom numbers safely
df["bedrooms"] = pd.to_numeric(
    df["bedrooms"].str.extract(r"(\d+)", expand=False),
    errors="coerce"
)

# Remove missing and invalid records
df = df.dropna(subset=["bedrooms", "location", "area", "price"])
df = df[(df["area"] > 0) & (df["price"] > 0)]

# Convert bedrooms to integer
df["bedrooms"] = df["bedrooms"].astype(int)

# Separate input and output
X = df[["bedrooms", "location", "area"]]
y = df["price"]

# Encode location
X = pd.get_dummies(X, columns=["location"], dtype=int)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Save datasets
X_train.to_csv("dataset/X_train.csv", index=False)
X_test.to_csv("dataset/X_test.csv", index=False)
y_train.to_csv("dataset/y_train.csv", index=False)
y_test.to_csv("dataset/y_test.csv", index=False)

print("\nPREPROCESSING COMPLETED!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Total features:", X.shape[1])
print("Remaining records:", len(df))
