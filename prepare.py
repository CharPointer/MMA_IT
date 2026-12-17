from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

DATA_DIR = Path(__file__).resolve().parent
CAP_COLUMNS = ["Bedrooms", "Bathrooms"]
LOG_COLUMNS = ["Indoor surface area", "Outdoor surface area"]
IMPUTE_COLUMNS = ["Bedrooms", "Bathrooms", "Indoor surface area", "Outdoor surface area"]
RAW_COLUMNS = [
    "Reference", "Location", "Price", "Title", "Bedrooms",
    "Bathrooms", "Indoor surface area", "Outdoor surface area", "Features",
]


def _is_missing(value):
    if value is None:
        return True
    if isinstance(value, (list, tuple)):
        return len(value) == 0
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _to_number(value):
    if _is_missing(value):
        return np.nan
    if isinstance(value, str):
        value = value.replace(",", "").strip()
        if value == "" or value.upper() in {"NA", "NAN", "NONE"}:
            return np.nan
    return float(value)


def _text(value):
    if _is_missing(value):
        return np.nan
    text = str(value).strip()
    return text if text else np.nan


def _property_type(record):
    property_type = _text(record.get("Property type", np.nan))
    if _is_missing(property_type):
        property_type = _text(record.get("Title", np.nan))
    if _is_missing(property_type):
        return np.nan
    # "3 Bedroom Apartment" -> "Apartment".
    cleaned = pd.Series([property_type], dtype="object")
    cleaned = cleaned.str.replace(r"^\d+\s+Bedroom\s+", "", regex=True)
    cleaned = cleaned.str.replace(r"^\d+\s+", "", regex=True)
    return cleaned.iloc[0]


def _read_raw(csv_path):
    df = pd.read_csv(csv_path, header=None, names=RAW_COLUMNS)
    df["Price"] = (
        df["Price"].str.replace("€", "", regex=False).str.replace(",", "", regex=False).astype(int)
    )
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.drop_duplicates(subset=["Reference"]).reset_index(drop=True)
    df["Property type"] = df["Title"].str.replace(r"^\d+\s+Bedroom\s+", "", regex=True)
    df["Property type"] = df["Property type"].str.replace(r"^\d+\s+", "", regex=True)
    return df


@lru_cache(maxsize=4)
def _kept_categories(csv_path_str: str):
    df = _read_raw(Path(csv_path_str))
    train_part = df.sample(frac=0.8, random_state=0)
    kept = {}
    for column in ("Location", "Property type"):
        counts = train_part[column].value_counts()
        kept[column] = [str(value) for value in counts[counts >= 30].index]
    return kept


@lru_cache(maxsize=4)
def _model_columns(training_path_str: str):
    columns = pd.read_csv(training_path_str, nrows=0).columns.tolist()
    return [column for column in columns if column not in ("Reference", "Price")]


@lru_cache(maxsize=4)
def _load_params(params_path_str: str):
    return json.loads(Path(params_path_str).read_text(encoding="utf-8"))


def prepare_record(record, data_dir=None):
    if isinstance(record, pd.DataFrame):
        if len(record) != 1:
            raise ValueError("prepare_record expects one listing")
        record = record.iloc[0].to_dict()
    elif isinstance(record, pd.Series):
        record = record.to_dict()
    elif not isinstance(record, dict):
        raise TypeError("record must be a dict of the original listing fields")

    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    params = _load_params(str(data_dir / "training_params.json"))
    raw_csv = data_dir / "properties.csv"
    if not raw_csv.exists():
        raw_csv = data_dir / "data" / "properties.csv"
    kept = _kept_categories(str(raw_csv))
    columns = _model_columns(str(data_dir / "training_data.csv"))

    features = record.get("Features", np.nan)
    if isinstance(features, (list, tuple)):
        features = "|".join(str(item).strip() for item in features if str(item).strip())

    frame = pd.DataFrame([{
        "Location": _text(record.get("Location", np.nan)),
        "Property type": _property_type(record),
        "Bedrooms": _to_number(record.get("Bedrooms", np.nan)),
        "Bathrooms": _to_number(record.get("Bathrooms", np.nan)),
        "Indoor surface area": _to_number(record.get("Indoor surface area", np.nan)),
        "Outdoor surface area": _to_number(record.get("Outdoor surface area", np.nan)),
        "Features": features,
    }])

    prepared = pd.DataFrame(0.0, index=frame.index, columns=columns)
    for column in IMPUTE_COLUMNS:
        prepared[column] = frame[column].astype("float64")

    for column in CAP_COLUMNS:
        bounds = params["outlier_caps"][column]
        values = prepared[column]
        prepared[column] = values.mask(values >= bounds["upper"], bounds["upper"]).mask(
            values <= bounds["lower"], bounds["lower"]
        )
    for column in LOG_COLUMNS:
        prepared[column] = np.log1p(prepared[column])
    for column in IMPUTE_COLUMNS:
        missing = prepared[column].isna()
        prepared[column + " missing"] = missing.astype(float)
        prepared[column] = prepared[column].fillna(params["impute_medians"][column])

    column_set = set(columns)
    for column in ("Location", "Property type"):
        values = frame[column].where(frame[column].isin(kept[column]), "Other")
        for idx, value in values.items():
            name = f"{column}_{value}"
            if name in column_set:
                prepared.at[idx, name] = 1.0

    for idx, raw_features in frame["Features"].fillna("").items():
        for part in str(raw_features).split("|"):
            name = "Feature_" + part
            if name in column_set:
                prepared.at[idx, name] = 1.0

    return prepared


def embed_images(images, clip_model, clip_proc, MAX_IMGS=10, device=None):
    pil = [Image.fromarray(i) if isinstance(i, np.ndarray) else i for i in images[:MAX_IMGS]]
    pil = [i.convert("RGB") for i in pil]
    if not pil:
        return None

    param = next(clip_model.parameters())
    model_device = torch.device(device) if device is not None else param.device
    model_dtype = param.dtype

    # CPU įrenginyje FP16 dažnai nepalaikomas arba labai lėtas -> perjungiame į FP32
    if model_device.type == "cpu" and model_dtype == torch.float16:
        clip_model.float()
        model_dtype = torch.float32

    x = clip_proc(images=pil, return_tensors="pt")["pixel_values"].to(
        device=model_device, dtype=model_dtype
    )
    with torch.no_grad():
        e = clip_model.get_image_features(pixel_values=x)
        if not torch.is_tensor(e):
            e = e.pooler_output
        e = F.normalize(e.float(), dim=-1).cpu().numpy()
    return e.mean(axis=0)


def add_image_features(prepared, images, pca, clip_model, clip_proc):
    emb = embed_images(images, clip_model, clip_proc) if images else None
    names = [f"img_{i}" for i in range(pca.n_components_)]
    z = np.zeros(len(names)) if emb is None else pca.transform(emb[None, :])[0]
    img_part = pd.DataFrame([z], columns=names, index=prepared.index)
    out = pd.concat([prepared, img_part], axis=1)
    out["has_images"] = 0.0 if emb is None else 1.0
    return out
