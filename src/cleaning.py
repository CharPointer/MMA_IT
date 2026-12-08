import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

csv_path = "data/properties.csv"

df = pd.read_csv(
    csv_path,
    header=None,
    names=["Reference", "Location", "Price", "Title","Bedrooms", "Bathrooms", "Indoor surface area", "Outdoor surface area", "Features"],
)
df["Price"] = (
    df["Price"].str.replace("€", "", regex=False).str.replace(",", "", regex=False).astype(int)
)
df.info()
df.describe()

print(f"\n{'='*50}\n")

continuous = ["Price", "Bedrooms", "Bathrooms", "Indoor surface area", "Outdoor surface area"]
for column in continuous:
    print(f"----$ {column} $----")
    print(f"missing values: {100 - (df[column].count() / 12086) * 100}%")
    print(f"median: {df[column].median()}")
    print(f"cardinality: {df[column].nunique()}")

print(f"\n{'='*50}\n")

categorical = ["Reference","Location","Title","Features"]
for column in categorical:
    print(f"----$ {column} $----")
    print(f"missing values: {100 - (df[column].count() / 12086) * 100}%")
    print(f"cardinality: {df[column].nunique()}")
    print(f"mode: {df[column].value_counts().index[0]}")
    print(f"mode frequancy: {df[column].value_counts().iloc[0]}")
    print(f"mode procentage: {df[column].value_counts().iloc[0] / df[column].value_counts().sum() * 100}%")
    print(f"2nd mode: {df[column].value_counts().index[1]}")
    print(f"2nd mode frequancy: {df[column].value_counts().iloc[1]}")
    print(f"2nd mode procentage: {df[column].value_counts().iloc[1] / df[column].value_counts().sum() * 100}%")

print(f"\n{'='*50}\n")

n_duplicates = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print(f"Number of duplicates: {n_duplicates}")

print(f"\n{'='*50}\n")

# Fix the split once, so the "Other" decision uses training rows only
train_idx = df.sample(frac=0.8, random_state=0).index
train_part = df.loc[train_idx]
# Group rare categories into "Other" (thresholds are a starting point)
for column, min_count in [("Location", 30), ("Title", 30)]:
    counts = train_part[column].value_counts()
    keep = counts[counts >= min_count].index
    df[column] = df[column].where(df[column].isin(keep), "Other")
    print(column, "->", df[column].nunique(), "categories")

# Features is a list joined by "|", not one category.
features = df["Features"].fillna("").str.get_dummies(sep="|")
features = features.loc[:, features.columns != ""]
keep = features.loc[train_idx].sum()
keep = keep[keep >= 30].index
features = features[keep].add_prefix("Feature_")
df = pd.concat([df.drop(columns=["Features"]), features], axis=1)
print("Features ->", features.shape[1], "columns")

print(f"\n{'='*50}\n")

# create dummies for categorical
categoricalFeatures = df.select_dtypes(include=["object", "string"]).columns.tolist()
print(categoricalFeatures)
for feature in categoricalFeatures:
    y = pd.get_dummies(df[feature], prefix=feature, drop_first=True)
    df.drop(columns=[feature], inplace=True)
    df = pd.concat([df, y], axis=1)
df.head()

print(f"\n{'='*50}\n")

def normalize_column(mdf, column, ref=None):  # minmax
    ref = mdf if ref is None else ref
    mn, mx = ref[column].min(), ref[column].max()
    return (mdf[column] - mn) / (mx - mn)

def outlier_detection(mdf, column, ref=None):
    mdf = mdf.copy()
    ref = mdf if ref is None else ref
    Q1 = ref[column].quantile(0.25)
    Q3 = ref[column].quantile(0.75)
    IQR = Q3 - Q1
    upperFilter = (mdf[column] >= Q3 + 1.5 * IQR)
    lowerFilter = (mdf[column] <= Q1 - 1.5 * IQR)
    mdf.loc[upperFilter, [column]] = Q3 + 1.5 * IQR
    mdf.loc[lowerFilter, [column]] = Q1 - 1.5 * IQR
    return mdf

df = df.astype("float64")
training_data = df.loc[train_idx].copy()
testing_data = df.drop(train_idx).copy()

# 1) cap outliers first, using the training set's fences for both sets
cap_columns = ["Bedrooms", "Bathrooms", "Indoor surface area", "Outdoor surface area"]
train_ref = training_data.copy()                       # unmodified training data for the statistics
for column in cap_columns:
    training_data = outlier_detection(training_data, column)
    testing_data = outlier_detection(testing_data, column, ref=train_ref)

missing_continues = ["Bedrooms", "Bathrooms", "Indoor surface area", "Outdoor surface area"]
for column in missing_continues:
    training_data[column + " missing"] = training_data[column].isna().astype(float)
    testing_data[column + " missing"] = testing_data[column].isna().astype(float)
    median = training_data[column].median()           # training median only
    training_data[column] = training_data[column].fillna(median)
    testing_data[column] = testing_data[column].fillna(median)

# 2) then normalize, using the capped training set's min/max for both sets
# Price stays in euros so it can be the target.
norm_columns = ["Bedrooms", "Bathrooms", "Indoor surface area", "Outdoor surface area"]
train_ref = training_data.copy()
for column in norm_columns:
    training_data[column] = normalize_column(training_data, column)
    testing_data[column] = normalize_column(testing_data, column, ref=train_ref)

print(training_data.shape, testing_data.shape)
training_data[["Price", "Bedrooms", "Bathrooms", "Indoor surface area", "Outdoor surface area"]].describe()