import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("cleaned_iris.csv")

print(df.describe())

print(df.median(numeric_only=True))

print(df.mode())

print(df.std(numeric_only=True))

df.hist(figsize=(10,8))
plt.show()

sns.boxplot(data=df.iloc[:, :-1])
plt.show()

sns.scatterplot(data=df, x=df.columns[0], y=df.columns[1], hue=df.columns[-1])
plt.show()

corr = df.select_dtypes(include="number").corr()

sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.show()