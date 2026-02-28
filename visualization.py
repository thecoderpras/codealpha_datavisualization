import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------
# STEP 1: Generate Large Dataset Automatically
# -------------------------------------------------

rows = 3000

data_generated = pd.DataFrame({
    "Date": pd.date_range(start="2022-01-01", periods=rows, freq="D"),
    "Category": np.random.choice(
        ["Electronics", "Clothing", "Furniture", "Groceries"], rows
    ),
    "Sales": np.random.randint(100, 2000, rows),
    "Marketing": np.random.randint(50, 500, rows),
    "Region": np.random.choice(
        ["North", "South", "East", "West"], rows
    ),
})

# Create Profit based on Sales & Marketing
data_generated["Profit"] = (
    data_generated["Sales"] * 0.3 - data_generated["Marketing"]
).astype(int)

# Save dataset
data_generated.to_csv("dataset.csv", index=False)

print("Large dataset created successfully!\n")

# -------------------------------------------------
# STEP 2: Load Dataset
# -------------------------------------------------

data = pd.read_csv("dataset.csv")
data["Date"] = pd.to_datetime(data["Date"])

print("Dataset Loaded Successfully!\n")
print(data.head())

# -------------------------------------------------
# STEP 3: Bar Chart – Category Distribution
# -------------------------------------------------

plt.figure(figsize=(8, 5))
data["Category"].value_counts().plot(kind="bar")
plt.title("Category Distribution")
plt.xlabel("Category")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# -------------------------------------------------
# STEP 4: Line Plot – Sales Trend Over Time
# -------------------------------------------------

plt.figure(figsize=(10, 5))
plt.plot(data["Date"], data["Sales"])
plt.title("Sales Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# -------------------------------------------------
# STEP 5: Correlation Heatmap (Numeric Only)
# -------------------------------------------------

numeric_data = data.select_dtypes(include=["number"])

plt.figure(figsize=(8, 6))
sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

print("\nVisualization Completed Successfully!")