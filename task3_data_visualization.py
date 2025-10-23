# task3_data_visualization.py
# ----------------------------
# 🎯 TASK 3: DATA VISUALIZATION
# Using Matplotlib to visualize the Iris dataset
# ----------------------------

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# ----------------------------
# STEP 1: Load the dataset
# ----------------------------
iris = load_iris(as_frame=True)
df = iris.frame

print("🚀 TASK 3: DATA VISUALIZATION ON IRIS DATASET\n")

# ----------------------------
# STEP 2: Line Chart (Example Trend)
# ----------------------------
# NOTE: Iris doesn’t have time data, so we simulate a trend
plt.figure(figsize=(8, 4))
plt.plot(df.index, df["sepal length (cm)"], color='purple', linewidth=1.5)
plt.title("Line Chart - Sepal Length Trend (Sample Index)")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# ----------------------------
# STEP 3: Bar Chart (Average Petal Length per Species)
# ----------------------------
species_means = df.groupby("target")[
    ["petal length (cm)"]
].mean()
species_means.index = iris.target_names  # Replace target numbers with species names

plt.figure(figsize=(6, 4))
plt.bar(species_means.index, species_means["petal length (cm)"], color=['#FFB6C1', '#87CEFA', '#90EE90'])
plt.title("Bar Chart - Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.tight_layout()
plt.show()

# ----------------------------
# STEP 4: Histogram (Sepal Width Distribution)
# ----------------------------
plt.figure(figsize=(6, 4))
plt.hist(df["sepal width (cm)"], bins=15, color='skyblue', edgecolor='black')
plt.title("Histogram - Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# ----------------------------
# STEP 5: Scatter Plot (Sepal Length vs Petal Length)
# ----------------------------
plt.figure(figsize=(7, 5))
for i, species in enumerate(iris.target_names):
    subset = df[df["target"] == i]
    plt.scatter(
        subset["sepal length (cm)"],
        subset["petal length (cm)"],
        label=species,
        alpha=0.7
    )

plt.title("Scatter Plot - Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.tight_layout()
plt.show()

print("✅ TASK 3 COMPLETED SUCCESSFULLY!\nAll four visualizations displayed.")
