"""
Task 1: Load and Explore the Iris Dataset
-----------------------------------------
Objectives:
- Load the dataset using pandas.
- Inspect its structure.
- Check for missing values.
- Clean (fill/drop) missing data.
"""

# ==============================
# 1. Import Required Libraries
# ==============================
import pandas as pd
from sklearn.datasets import load_iris


# ==============================
# 2. Load the Iris Dataset
# ==============================
def load_dataset():
    """Load Iris dataset into a pandas DataFrame."""
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    return df


# ==============================
# 3. Explore the Dataset
# ==============================
def explore_dataset(df):
    """Display dataset overview."""
    print("\n🔹 FIRST 5 ROWS:")
    print(df.head())

    print("\n🔹 DATASET INFO:")
    df.info()

    print("\n🔹 SUMMARY STATISTICS:")
    print(df.describe())

    print("\n🔹 MISSING VALUES PER COLUMN:")
    print(df.isnull().sum())


# ==============================
# 4. Clean the Dataset
# ==============================
def clean_dataset(df):
    """Clean missing values (if any)."""
    df_clean = df.dropna()  # Iris has none, but keep for structure
    print("\n✅ Dataset cleaned successfully.")
    print(f"Shape after cleaning: {df_clean.shape}")
    return df_clean


# ==============================
# 5. Main Function
# ==============================
def main():
    print("🚀 TASK 1: LOAD & EXPLORE IRIS DATASET")
    df = load_dataset()
    explore_dataset(df)
    df_clean = clean_dataset(df)
    print("\n✅ TASK COMPLETED SUCCESSFULLY!")


# ==============================
# 6. Entry Point
# ==============================
if __name__ == "__main__":
    main()
