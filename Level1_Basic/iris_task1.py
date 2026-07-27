import pandas as pd
df = pd.read_csv('1_iris.csv')
print(df.head())
print(df.shape)
print(df.columns)
print(df.describe())
print(df['species'].value_counts())
print(df.corr(numeric_only=True))

import seaborn as sns
import matplotlib.pyplot as plt

# Correlation heatmap
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('correlation_heatmap.png')
plt.show()

# Distributions
df.hist(figsize=(10, 8))
plt.suptitle('Feature Distributions')
plt.savefig('distributions.png')
plt.show()

# Box plot
sns.boxplot(data=df, x='species', y='petal_length')
plt.title('Petal Length by Species')
plt.savefig('boxplot_petal_length.png')
plt.show()

#Bar plot
df.groupby('species')['petal_length'].mean().plot(kind='bar', color=['skyblue', 'salmon', 'lightgreen'])
plt.title('Average Petal Length by Species')
plt.xlabel('Specie')
plt.ylabel('Petal Length (cm)')
plt.savefig('bar_avg_petal_length.png')
plt.show()

#Line Chart
df.groupby('species')[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']].mean().plot(kind='line', marker='o')
plt.title('Average Measurements by Species')
plt.xlabel('Species')
plt.ylabel('Measurement (cm)')
plt.savefig('line_avg_measurements.png')
plt.show()

#Scatter plot
sns.scatterplot(data=df, x='petal_length', y='petal_width', hue='species')
plt.title('Petal Length vs Width by Species')
plt.savefig('scatter_petal.png')
plt.show()