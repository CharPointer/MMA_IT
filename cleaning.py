import json
import pandas as pd
import numpy as np
from pathlib import Path

LAND = {"Plot", "Land"}
DWELLING = {
    "Apartment", "Studio", "Ground Flat", "Penthouse", "Duplex",
    "Bungalow", "House", "Cave House", "Sheltered Housing",
}

def repair_misplaced(row):
    values = [v for v in (row["Bedrooms"], row["Bathrooms"]) if pd.notna(v)]
    small = [v for v in values if v <= 15]
    large = [v for v in values if v > 15]
    row["Bedrooms"] = np.nan
    row["Bathrooms"] = np.nan
    if (
        row["Property type"] in DWELLING
        and len(small) == 1
        and float(small[0]).is_integer()
        and 1 <= small[0] <= 6
    ):
        row["Bedrooms"] = small[0]
    elif len(small) == 1 and not float(small[0]).is_integer():
        row["Bathrooms"] = small[0]
    if not large:
        return row
    if row["Property type"] in LAND:
        largest = max(large)
        smallest = min(large)
        if pd.isna(row["Outdoor surface area"]):
            row["Outdoor surface area"] = largest
        if (
            len(large) >= 2
            and smallest <= 2000
            and smallest < largest
            and pd.isna(row["Indoor surface area"])
        ):
            row["Indoor surface area"] = smallest
        return row
    if len(large) == 1 and pd.isna(row["Indoor surface area"]):
        row["Indoor surface area"] = large[0]
    elif len(large) >= 2:
        if pd.isna(row["Indoor surface area"]):
            row["Indoor surface area"] = min(large)
        if pd.isna(row["Outdoor surface area"]):
            row["Outdoor surface area"] = max(large)
    return row

def normalize_column(mdf, column, ref=None): 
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

def clean_data(csv_path=None, save_dir=None):
    csv_path = Path(csv_path) if csv_path is not None else Path(__file__).resolve().parent / "properties.csv"

    df = pd.read_csv(
            csv_path,
            header=None,
            names=[
                "Reference", "Location", "Price", "Title", "Bedrooms",
                "Bathrooms", "Indoor surface area", "Outdoor surface area", "Features",
            ],
        )
    df["Price"] = (
            df["Price"].str.replace("€", "", regex=False).str.replace(",", "", regex=False).astype(int)
        )

    n_exact_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    n_ref_duplicates = int(df.duplicated(subset=["Reference"]).sum())
    df = df.drop_duplicates(subset=["Reference"]).reset_index(drop=True)
    print(f"Removed {n_exact_duplicates} exact duplicates and {n_ref_duplicates} duplicate Reference rows")

    # "3 Bedroom Apartment" -> "Apartment". A leading number with no
    # "Bedroom" word, as in "1 Detached Villa", is not a bedroom count.
    df["Property type"] = df["Title"].str.replace(r"^\d+\s+Bedroom\s+", "", regex=True)
    df["Property type"] = df["Property type"].str.replace(r"^\d+\s+", "", regex=True)

    stated_beds = pd.to_numeric(
        df["Title"].str.extract(r"^(\d+)\s+Bedroom\b", expand=False), errors="coerce"
    )
    bath_ok = df["Bathrooms"].isna() | df["Bathrooms"].le(40)
    bed_ok = df["Bedrooms"].isna() | df["Bedrooms"].le(20)
    rooms_are_real = stated_beds.notna() | (
        df["Indoor surface area"].notna() & bed_ok & bath_ok
    )

    area_cols = ["Bedrooms", "Bathrooms", "Indoor surface area", "Outdoor surface area"]
    misplaced = ~rooms_are_real
    if misplaced.any():
        df.loc[misplaced, area_cols] = df.loc[misplaced].apply(repair_misplaced, axis=1)[area_cols]

    # A 2-bedroom home cannot have dozens of bathrooms; also catch extreme counts when Bedrooms is missing.
    bad_baths = rooms_are_real & (
        (df["Bathrooms"].gt(df["Bedrooms"] * 2) & df["Bathrooms"].ge(10))
        | (df["Bedrooms"].isna() & df["Bathrooms"].gt(20))
    )
    df.loc[bad_baths, "Bathrooms"] = np.nan

    # Built area above 20,000 m2 is a land size stored in the wrong column.
    too_big_indoor = df["Indoor surface area"] > 20000
    move_to_outdoor = too_big_indoor & df["Outdoor surface area"].isna()
    df.loc[move_to_outdoor, "Outdoor surface area"] = df.loc[move_to_outdoor, "Indoor surface area"]
    df.loc[too_big_indoor, "Indoor surface area"] = np.nan

    # Preserve 0 bedrooms for Studios; treat 0 rooms as missing otherwise.
    zero_beds = (df["Bedrooms"] == 0) & (df["Property type"] != "Studio")
    df.loc[zero_beds, "Bedrooms"] = np.nan
    df["Bathrooms"] = df["Bathrooms"].replace(0, np.nan)

    # Reference stays as the original id and is not encoded or scaled.
    df = df.drop(columns=["Title"])
    print(f"Repaired room/area columns: {int(misplaced.sum())} rows")

    print(f"\n{'='*50}\n")

    # Fix the split once, so the "Other" decision uses training rows only
    train_idx = df.sample(frac=0.8, random_state=0).index
    train_part = df.loc[train_idx]
    # Group rare categories into "Other" (thresholds are a starting point)
    for column, min_count in [("Location", 30), ("Property type", 30)]:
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

    # Create dummies for categorical columns
    categorical_features = [
        column
        for column in df.select_dtypes(include=["object", "string"]).columns
        if column != "Reference"
    ]
    print("Categorical features:", categorical_features)
    for feature in categorical_features:
        y = pd.get_dummies(df[feature], prefix=feature, drop_first=True)
        df.drop(columns=[feature], inplace=True)
        df = pd.concat([df, y], axis=1)

    print(f"\n{'='*50}\n")

    value_columns = [column for column in df.columns if column != "Reference"]
    df[value_columns] = df[value_columns].astype("float64")
    training_data = df.loc[train_idx].copy()
    testing_data = df.drop(train_idx).copy()

    # 1) Cap outliers first, using the training set's fences for both sets.
    # Both area columns are left uncapped. Their IQR fences sit inside the
    # real range of villas and plots. log1p compresses that skew and keeps the order.
    cap_columns = ["Bedrooms", "Bathrooms"]
    train_ref = training_data.copy()  # unmodified training data for the statistics
    outlier_caps = {}
    for column in cap_columns:
        q1 = train_ref[column].quantile(0.25)
        q3 = train_ref[column].quantile(0.75)
        iqr = q3 - q1
        outlier_caps[column] = {
            "q1": float(q1),
            "q3": float(q3),
            "lower": float(q1 - 1.5 * iqr),
            "upper": float(q3 + 1.5 * iqr),
        }
        training_data = outlier_detection(training_data, column)
        testing_data = outlier_detection(testing_data, column, ref=train_ref)

    for column in ["Indoor surface area", "Outdoor surface area"]:
        training_data[column] = np.log1p(training_data[column])
        testing_data[column] = np.log1p(testing_data[column])

    missing_continuous = ["Bedrooms", "Bathrooms", "Indoor surface area", "Outdoor surface area"]
    impute_medians = {}
    for column in missing_continuous:
        training_data[column + " missing"] = training_data[column].isna().astype(float)
        testing_data[column + " missing"] = testing_data[column].isna().astype(float)
        median = training_data[column].median()  # training median only
        impute_medians[column] = float(median)
        training_data[column] = training_data[column].fillna(median)
        testing_data[column] = testing_data[column].fillna(median)

    # 2) Then normalize, using the training set's min/max for both sets.
    # Both area columns are already log1p-transformed. Price stays in euros.
    norm_columns = ["Bedrooms", "Bathrooms", "Indoor surface area", "Outdoor surface area"]
    train_ref = training_data.copy()
    minmax = {}
    for column in norm_columns:
        minmax[column] = {
            "min": float(train_ref[column].min()),
            "max": float(train_ref[column].max()),
        }
        training_data[column] = normalize_column(training_data, column)
        testing_data[column] = normalize_column(testing_data, column, ref=train_ref)

    # Training-split values reused when preparing the test split.
    training_params = {
        "outlier_caps": outlier_caps,
        "impute_medians": impute_medians,
        "minmax": minmax,
    }

    print("Train / Test shapes:", training_data.shape, testing_data.shape)
    print(
        training_data[
            ["Price", "Bedrooms", "Bathrooms", "Indoor surface area", "Outdoor surface area"]
        ].describe()
    )

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        training_data.to_csv(out_dir / "training_data.csv", index=False)
        testing_data.to_csv(out_dir / "testing_data.csv", index=False)
        params_path = out_dir / "training_params.json"
        params_path.write_text(
            json.dumps(training_params, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Saved cleaned datasets to {out_dir}")
        print(f"Saved training parameters to {params_path}")

    return training_data, testing_data


if __name__ == "__main__":
    clean_data(csv_path="properties.csv", save_dir=Path(__file__).resolve().parent)