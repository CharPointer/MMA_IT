"""Universalus prognozavimo modulis (suderinamas su app.py ir visomis naujomis architektūromis)."""
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from ml.embeddings import (
    PropertyEmbeddingStore,
    extract_embeddings_for_images,
    load_vision_encoder,
)
from ml.metrics import safe_expm1
from ml.nn import PyTorchPriceRegressor
from prepare import add_image_features, prepare_record


class PricePredictor:
    """
    Modeliui agnostinis prognozuotojas:
    palaiko Ridge, RandomForest, HGBR, LightGBM ir PyTorch NN (su PCA, Ridge-OOF arba Attention).
    """

    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.model_key: str = bundle["model_key"]
        self.model_label: str = bundle.get("model_label", self.model_key)
        self.image_method: str = bundle.get("image_method", "none")
        self.encoder_key: str = bundle.get("encoder_key", "clip-vit-b32")
        self.tab_cols: list[str] = bundle["tab_cols"]
        self.final_cols: list[str] = bundle.get("final_cols", self.tab_cols)
        self.scaler = bundle.get("scaler")
        self.image_extractor = bundle.get("image_extractor")

        if bundle.get("is_pytorch", False):
            self.estimator = PyTorchPriceRegressor.from_cpu_state(bundle["nn_state"], device="cpu")
        else:
            self.estimator = bundle["estimator"]

        self._vision_model = None
        self._vision_proc = None

    @classmethod
    def load(cls, path: Path | str) -> "PricePredictor":
        bundle = joblib.load(path)
        if isinstance(bundle, dict) and "predictor_bundle" in bundle:
            bundle = bundle["predictor_bundle"]
        return cls(bundle)

    def _get_vision_encoder(self, clip_model=None, clip_proc=None):
        if self.encoder_key == "clip-vit-b32" and clip_model is not None and clip_proc is not None:
            return clip_model, clip_proc
        if self._vision_model is None or self._vision_proc is None:
            self._vision_model, self._vision_proc = load_vision_encoder(
                self.encoder_key, device="cpu"
            )
        return self._vision_model, self._vision_proc

    def predict_log_dataframe(
        self,
        df: pd.DataFrame,
        store: Optional[PropertyEmbeddingStore] = None,
    ) -> np.ndarray:
        """Prognozuoja log1p(Price) visam DataFrame (naudojama testavimo vertinimui)."""
        X_tab = df[self.tab_cols].copy()

        if self.bundle.get("is_pytorch", False):
            X_arr = self.scaler.transform(X_tab) if self.scaler is not None else X_tab.to_numpy(dtype=np.float32)
            bags = None
            if self.image_method == "attention":
                if store is None:
                    bags = [None] * len(df)
                else:
                    bags = store.get_bags(df["Reference"])
            return self.estimator.predict(X_arr, img_bags=bags)

        X_full = X_tab
        if self.image_method in ("ridge_oof", "pca") and self.image_extractor is not None:
            if store is None:
                empty_mean = pd.DataFrame(dtype=np.float32)
                img_feats = self.image_extractor.transform(df["Reference"], empty_mean)
            else:
                img_feats = self.image_extractor.transform(df["Reference"], store.mean_emb)
            X_full = pd.concat([X_tab, img_feats], axis=1)

        X_full = X_full[self.final_cols]
        if self.scaler is not None:
            X_in = self.scaler.transform(X_full)
        elif self.model_key == "lgbm":
            X_in = X_full.to_numpy(dtype=np.float32)
        else:
            X_in = X_full
        return self.estimator.predict(X_in)

    def predict_record(
        self,
        record: dict,
        images=None,
        clip_model=None,
        clip_proc=None,
        data_dir=None,
    ) -> float:
        """Prognozuoja kainą (EUR) vienam nekilnojamojo turto objektui."""
        row = prepare_record(record, data_dir=data_dir)
        X_tab = row[self.tab_cols].copy()

        bag = None
        if images and self.image_method != "none":
            v_model, v_proc = self._get_vision_encoder(clip_model, clip_proc)
            bag = extract_embeddings_for_images(images, v_model, v_proc, self.encoder_key)

        if self.bundle.get("is_pytorch", False):
            X_arr = self.scaler.transform(X_tab) if self.scaler is not None else X_tab.to_numpy(dtype=np.float32)
            pred_log = self.estimator.predict(X_arr, img_bags=[bag] if self.image_method == "attention" else None)[0]
            return float(safe_expm1(pred_log))

        X_full = X_tab
        if self.image_method == "ridge_oof" and self.image_extractor is not None:
            mean_vec = None if bag is None else bag.mean(axis=0)
            feats = self.image_extractor.transform_single(mean_vec)
            for k, v in feats.items():
                X_full[k] = v
        elif self.image_method == "pca" and self.image_extractor is not None:
            mean_vec = None if bag is None else bag.mean(axis=0)
            n_comp = self.image_extractor.n_components
            z = np.zeros(n_comp, dtype=np.float32) if mean_vec is None else self.image_extractor.pca_.transform(mean_vec[None, :])[0]
            X_full["has_images"] = 0.0 if mean_vec is None else 1.0
            for i in range(n_comp):
                X_full[f"img_{i}"] = float(z[i])

        X_full = X_full[self.final_cols]
        if self.scaler is not None:
            X_in = self.scaler.transform(X_full)
        elif self.model_key == "lgbm":
            X_in = X_full.to_numpy(dtype=np.float32)
        else:
            X_in = X_full
        pred_log = self.estimator.predict(X_in)[0]
        return float(safe_expm1(pred_log))


def predict(x, random_forest, pca, images=None, clip_model=None, clip_proc=None):
    """
    Suderinamumo sąsaja su app.py.
    Palaiko tiek naują PricePredictor objektą, tiek senąjį (RandomForest, PCA) formatą.
    """
    if isinstance(random_forest, PricePredictor):
        return random_forest.predict_record(
            x, images=images, clip_model=clip_model, clip_proc=clip_proc
        )
    if isinstance(random_forest, dict) and "model_key" in random_forest:
        predictor = PricePredictor(random_forest)
        return predictor.predict_record(
            x, images=images, clip_model=clip_model, clip_proc=clip_proc
        )

    # Senasis (RandomForest + PCA) kelias
    if images and (clip_model is None or clip_proc is None):
        clip_model, clip_proc = load_vision_encoder("clip-vit-b32", device="cpu")

    row = prepare_record(x)
    row = add_image_features(row, images, pca, clip_model, clip_proc)
    row = row[random_forest.feature_names_in_]
    return float(safe_expm1(random_forest.predict(row))[0])
