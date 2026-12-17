"""Modelių registras: tiesinė regresija, medžiai, gradientinis stiprinimas ir PyTorch NN."""
import importlib.util

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV

from ml.config import RANDOM_STATE
from ml.nn import PyTorchPriceRegressor

HAS_LIGHTGBM = bool(importlib.util.find_spec("lightgbm"))


def build_tabular_estimator(model_key: str, fast: bool = False):
    """Grąžina scikit-learn / GBDT regresorių pagal raktą."""
    if model_key == "ridge":
        return RidgeCV(alphas=np.logspace(-2, 4, 25))
    if model_key == "rf":
        return RandomForestRegressor(
            n_estimators=60 if fast else 250,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    if model_key == "hgbr":
        return HistGradientBoostingRegressor(
            max_iter=150 if fast else 400,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=15,
            l2_regularization=1.0,
            early_stopping=True,
            random_state=RANDOM_STATE,
        )
    if model_key == "lgbm":
        if not HAS_LIGHTGBM:
            raise ImportError("LightGBM neįdiegtas šiame įrenginyje.")
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=200 if fast else 800,
            learning_rate=0.03,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            reg_lambda=2.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
    raise ValueError(f"Nežinomas lentelinio modelio raktas: {model_key}")


# Neuroninių tinklų architektūrų konfigūracijos dydžių palyginimui
NN_ARCHS = {
    "nn_small": {
        "display_name": "NN (Mažas: 64-32)",
        "hidden_dims": (64, 32),
        "dropout": 0.15,
        "img_proj_dim": 16,
        "lr": 1.5e-3,
    },
    "nn_medium": {
        "display_name": "NN (Vidutinis: 256-128-64)",
        "hidden_dims": (256, 128, 64),
        "dropout": 0.25,
        "img_proj_dim": 32,
        "lr": 1e-3,
    },
    "nn_large": {
        "display_name": "NN (Didelis: 512-256-128)",
        "hidden_dims": (512, 256, 128),
        "dropout": 0.30,
        "img_proj_dim": 64,
        "lr": 8e-4,
    },
}

TABULAR_MODEL_LABELS = {
    "ridge": "Tiesinė regresija (Ridge)",
    "rf": "Atsitiktinis miškas (RF)",
    "hgbr": "Gradientinis stiprinimas (HGBR)",
    "lgbm": "LightGBM",
}


def build_nn_estimator(
    nn_key: str,
    use_images: bool = False,
    epochs: int = 60,
    patience: int = 10,
    batch_size: int = 128,
    device: str | None = None,
) -> PyTorchPriceRegressor:
    """Sukuria PyTorch regresorių pagal pasirinktą dydį."""
    cfg = NN_ARCHS[nn_key]
    return PyTorchPriceRegressor(
        hidden_dims=cfg["hidden_dims"],
        dropout=cfg["dropout"],
        use_images=use_images,
        img_proj_dim=cfg["img_proj_dim"],
        lr=cfg["lr"],
        weight_decay=1e-3,
        batch_size=batch_size,
        epochs=epochs,
        patience=patience,
        random_state=RANDOM_STATE,
        device=device,
    )
