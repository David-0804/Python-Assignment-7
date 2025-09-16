# iris_analysis.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Task 1: Load and Explore the Dataset
try:
    iris_raw = load_iris()
    iris_df = pd.DataFrame(data=iris_raw.data, columns=iris_raw.feature_names)
    iris_df['species'] = pd.Categorical.from_codes(iris_raw.target, iris_raw.target_names)
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# Display first few rows
print("First 5 rows of the dataset:")
print(iris_df.head())

# Check data types and missing values
print("\nData types:")
print(iris_df.dtypes)

print("\nMissing values:")
print(iris_df.isnull().sum())

# Clean dataset (no missing values in Iris, but placeholder for practice)
iris_df.dropna(inplace=True)

# Task 2: Basic Data Analysis
print("\nBasic statistics:")
print(iris_df.describe())

# Group by species and compute mean of numerical columns
grouped_means = iris_df.groupby('species').mean(numeric_only=True)
print("\nMean values grouped by species:")
print(grouped_means)

# Observations
print("\nObservations:")
print("- Setosa has the smallest petal measurements.")
print("- Virginica tends to have the largest sepal and petal dimensions.")
print("- Petal length and width show strong species differentiation.")

# Task 3: Data Visualization
sns.set_theme(style="whitegrid")

# Line chart (simulated time-series by index)
plt.figure(figsize=(8, 4))
plt.plot(iris_df.index, iris_df['sepal length (cm)'], label='Sepal Length')
plt.plot(iris_df.index, iris_df['petal length (cm)'], label='Petal Length')
plt.title("Trend of Sepal and Petal Length Over Samples")
plt.xlabel("Sample Index")
plt.ylabel("Length (cm)")
plt.legend()
plt.tight_layout()
plt.show()

# Bar chart: Average petal length per species
plt.figure(figsize=(6, 4))
sns.barplot(x=grouped_means.index, y=grouped_means['petal length (cm)'])
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.tight_layout()
plt.show()

# Histogram: Distribution of sepal width
plt.figure(figsize=(6, 4))
sns.histplot(iris_df['sepal width (cm)'], bins=15, kde=True)
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Scatter plot: Sepal length vs Petal length
plt.figure(figsize=(6, 4))
sns.scatterplot(data=iris_df, x='sepal length (cm)', y='petal length (cm)', hue='species')
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.tight_layout()
plt.show()