
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/house_data.csv")

# Remove unnecessary index column
df = df.drop(columns=["index"])

print("DATASET INFORMATION")
print(df.info())

print("\nPRICE STATISTICS")
print(df["price"].describe())

print("\nTOP 10 LOCATIONS")
print(df["location"].value_counts().head(10))

# 1. House price distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["price"], kde=True)
plt.title("House Price Distribution")
plt.xlabel("Price (Lakhs)")
plt.savefig("dataset/price_distribution.png")
plt.show()

# 2. Area vs Price
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="area", y="price")
plt.title("Area vs House Price")
plt.savefig("dataset/area_vs_price.png")
plt.show()

# 3. Location-wise average price
plt.figure(figsize=(12, 6))
location_price = df.groupby("location")["price"].mean().sort_values(ascending=False).head(10)
sns.barplot(x=location_price.values, y=location_price.index)
plt.title("Top 10 Locations by Average Price")
plt.savefig("dataset/location_prices.png")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
