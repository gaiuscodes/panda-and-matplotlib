"""
Task 2: Basic Data Analysis
---------------------------
Objectives:
- Compute basic statistics of numeric columns.
- Group by categorical column (species) and compute means.
- Identify simple patterns or insights from the dataset.
"""

# ==============================
# 1. Import Libraries
# ==============================
import pandas as pd
from sklearn.datasets import load_iris

# ==============================
# 2. Load the Dataset
# ==============================
def load_dataset():
    """Load Iris dataset into a pandas DataFrame."""
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    return df

# ==============================
# 3. Compute Basic Statistics
# ==============================
def basic_statistics(df):
    """Display descriptive statistics (mean, std, etc.)"""
    print("\n📊 BASIC STATISTICS FOR NUMERICAL COLUMNS:")
    print(df.describe())

# ==============================
# 4. Grouping and Aggregation
# ==============================
def group_analysis(df):
    """Group data by species and compute mean values."""
    print("\n🔹 MEAN VALUES GROUPED BY SPECIES:")
    group_means = df.groupby("species").mean(numeric_only=True)
    print(group_means)
    return group_means

# ==============================
# 5. Identify Simple Patterns
# ==============================
def identify_patterns(group_means):
    """Print interesting findings from the grouped data."""
    print("\n💡 OBSERVATIONS & PATTERNS:")
    print("- Iris Setosa generally has smaller petals and sepals.")
    print("- Iris Virginica has the largest petal length and width.")
    print("- Iris Versicolor falls between the two, as a middle category.")
    print("\n👉 Based on these means, species are distinguishable by petal size.")

# ==============================
# 6. Main Function
# ==============================
def main():
    print("🚀 TASK 2: BASIC DATA ANALYSIS ON IRIS DATASET")
    df = load_dataset()
    basic_statistics(df)
    group_means = group_analysis(df)
    identify_patterns(group_means)
    print("\n✅ TASK 2 COMPLETED SUCCESSFULLY!")

# ==============================
# 7. Entry Point
# ==============================
if __name__ == "__main__":
    main()
