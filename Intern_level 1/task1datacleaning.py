import pandas as pd

df = pd.read_csv("iris.csv")

print(df.head())

print(df.info())

print("Shape of Dataset:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

df = df.dropna()

print("\nDuplicate Rows:", df.duplicated().sum())

df = df.drop_duplicates()

df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

if 'species' in df.columns:
    df['species'] = df['species'].str.strip().str.lower()

print("\nCleaned Dataset:")
print(df.head())

df.to_csv("cleaned_iris.csv", index=False)

print("\nData Cleaning and Preprocessing Completed Successfully!")