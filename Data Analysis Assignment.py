# 📊 Assignment: Data Analysis and Visualization with Pandas and Matplotlib

# --- Imports ---
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- Task 1: Load and Explore the Dataset ---

try:
    # Load the dataset (using Iris from seaborn for demonstration)
    df = sns.load_dataset('iris')  # Alternatively, use pd.read_csv('your_dataset.csv')
    print("\nFirst 5 rows:")
    print(df.head())

    # Data types and missing values
    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    # Clean data: drop missing (if any)
    df.dropna(inplace=True)

except FileNotFoundError:
    print("Error: File not found.")
except Exception as e:
    print(f"An error occurred: {e}")

# --- Task 2: Basic Data Analysis ---
print("\nDescriptive Statistics:")
print(df.describe())

# Group by species and compute the mean of numerical columns
print("\nMean values by species:")
print(df.groupby('species').mean())

# --- Task 3: Data Visualization ---
plt.figure(figsize=(12, 8))

# 1. Line chart (mock time-series using index)
plt.subplot(2, 2, 1)
df_sorted = df.sort_index()
plt.plot(df_sorted.index, df_sorted['sepal_length'], label='Sepal Length')
plt.title('Line Chart: Sepal Length Over Index')
plt.xlabel('Index')
plt.ylabel('Sepal Length')
plt.legend()

# 2. Bar chart: Average petal length per species
plt.subplot(2, 2, 2)
df.groupby('species')['petal_length'].mean().plot(kind='bar', color='skyblue')
plt.title('Bar Chart: Avg Petal Length by Species')
plt.ylabel('Average Petal Length')
plt.xlabel('Species')

# 3. Histogram: Distribution of sepal width
plt.subplot(2, 2, 3)
plt.hist(df['sepal_width'], bins=10, color='lightgreen', edgecolor='black')
plt.title('Histogram: Sepal Width Distribution')
plt.xlabel('Sepal Width')
plt.ylabel('Frequency')

# 4. Scatter plot: Sepal vs Petal Length
plt.subplot(2, 2, 4)
sns.scatterplot(data=df, x='sepal_length', y='petal_length', hue='species')
plt.title('Scatter Plot: Sepal vs Petal Length')
plt.xlabel('Sepal Length')
plt.ylabel('Petal Length')

plt.tight_layout()
plt.show()

# --- Findings & Observations ---
# - Iris-virginica has the highest average petal length.
# - Sepal length shows a general increasing pattern over the index.
# - Sepal width is roughly normally distributed.
# - There is a positive correlation between sepal and petal lengths.

# Note: Replace iris dataset with your own CSV file if needed by uncommenting and adjusting the line:
# df = pd.read_csv('your_dataset.csv')
