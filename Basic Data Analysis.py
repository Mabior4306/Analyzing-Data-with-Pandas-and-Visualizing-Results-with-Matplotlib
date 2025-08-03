import pandas as pd
from sklearn.datasets import load_iris

# Load the dataset
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# 1. Basic statistics
print("📊 Descriptive Statistics:")
print(df.describe())

# Additional metrics
print("\n📐 Median and Standard Deviation:")
print(df.agg(['median', 'std']))

# 2. Grouping by species
print("\n📂 Mean of each feature by species:")
grouped = df.groupby('species').mean()
print(grouped)

# 3. Observations (example)
print("\n🔍 Observations:")
print("- Setosa tends to have the shortest sepals and petals.")
print("- Virginica shows the largest values for petal length and width.")
print("- Petal length appears to be a strong differentiator between species.")
