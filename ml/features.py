"""Požymių paruošimas: selektyvus standartizavimas ir vaizdų požymių konstravimas."""
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from ml.config import CONTINUOUS_COLS, NON_FEATURE_COLS


def get_tabular_columns(df: pd.DataFrame) -> list[str]:
    """Grąžina lentelinių požymių stulpelius (be tikslo ir identifikatorių)."""
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


class ContinuousOnlyScaler(BaseEstimator, TransformerMixin):
    """Standartizuoja TIK tolydžius stulpelius; dvejetainiai (0/1) požymiai paliekami nepakeisti."""

    def __init__(self, continuous_cols: Optional[list[str]] = None):
        self.continuous_cols = continuous_cols or list(CONTINUOUS_COLS)
        self.scaler_ = StandardScaler()
        self.cont_indices_: list[int] = []
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_ = list(X.columns)
        self.cont_indices_ = [
            i for i, col in enumerate(self.feature_names_) if col in self.continuous_cols
        ]
        if self.cont_indices_:
            self.scaler_.fit(X.iloc[:, self.cont_indices_].to_numpy(dtype=np.float64))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        arr = X.to_numpy(dtype=np.float32, copy=True)
        if self.cont_indices_:
            arr[:, self.cont_indices_] = self.scaler_.transform(
                arr[:, self.cont_indices_].astype(np.float64)
            ).astype(np.float32)
        return arr


class OOFImageRidgeExtractor:
    """
    Prižiūrimas vaizdų požymių konstruktorius medžiams ir tiesiniams modeliams.
    Naudoja visus D vaizdo įterpimo matmenis su L2 reguliarizacija (RidgeCV),
    o mokymo daliai generuoja out-of-fold prognozes be duomenų nutekėjimo.
    """

    def __init__(self, alphas=None, n_inner_splits: int = 5, random_state: int = 0):
        self.alphas = alphas if alphas is not None else np.logspace(-1, 4, 25)
        self.n_inner_splits = n_inner_splits
        self.random_state = random_state
        self.ridge_: Optional[RidgeCV] = None
        self.fallback_log_price_: float = 0.0

    def fit_transform_train(
        self,
        references: pd.Series,
        y_log: np.ndarray,
        mean_emb: pd.DataFrame,
    ) -> pd.DataFrame:
        refs = references.astype(str).values
        has_img = np.array([r in mean_emb.index for r in refs], dtype=bool)
        self.fallback_log_price_ = float(np.mean(y_log))

        oof_pred = np.full(len(refs), self.fallback_log_price_, dtype=np.float32)
        if has_img.sum() >= self.n_inner_splits:
            X_img = mean_emb.loc[refs[has_img]].to_numpy(dtype=np.float32)
            y_img = np.asarray(y_log, dtype=np.float64)[has_img]

            inner_kf = KFold(
                n_splits=self.n_inner_splits,
                shuffle=True,
                random_state=self.random_state,
            )
            oof_vals = cross_val_predict(
                RidgeCV(alphas=self.alphas),
                X_img,
                y_img,
                cv=inner_kf,
            )
            oof_pred[has_img] = oof_vals.astype(np.float32)

            self.ridge_ = RidgeCV(alphas=self.alphas).fit(X_img, y_img)
        else:
            self.ridge_ = None

        return pd.DataFrame(
            {
                "has_images": has_img.astype(np.float32),
                "img_ridge_log_price": oof_pred,
            },
            index=references.index,
        )

    def transform(self, references: pd.Series, mean_emb: pd.DataFrame) -> pd.DataFrame:
        refs = references.astype(str).values
        has_img = np.array([r in mean_emb.index for r in refs], dtype=bool)
        preds = np.full(len(refs), self.fallback_log_price_, dtype=np.float32)

        if self.ridge_ is not None and has_img.any():
            X_img = mean_emb.loc[refs[has_img]].to_numpy(dtype=np.float32)
            preds[has_img] = self.ridge_.predict(X_img).astype(np.float32)

        return pd.DataFrame(
            {
                "has_images": has_img.astype(np.float32),
                "img_ridge_log_price": preds,
            },
            index=references.index,
        )

    def transform_single(self, mean_vec: Optional[np.ndarray]) -> dict:
        """Transformuoja vieno objekto vidurkintą įterpimą prognozavimo metu."""
        if mean_vec is None or self.ridge_ is None:
            return {
                "has_images": 0.0,
                "img_ridge_log_price": float(self.fallback_log_price_),
            }
        pred = float(self.ridge_.predict(mean_vec.reshape(1, -1))[0])
        return {
            "has_images": 1.0,
            "img_ridge_log_price": pred,
        }


class PCAImageExtractor:
    """Neprižiūrimas PCA vaizdų požymių konstruktorius (palyginimui su baziniu metodu)."""

    def __init__(self, n_components: int = 16, random_state: int = 0):
        self.n_components = n_components
        self.random_state = random_state
        self.pca_: Optional[PCA] = None
        self.col_names_: list[str] = [f"img_{i}" for i in range(n_components)]

    def fit_transform_train(
        self,
        references: pd.Series,
        y_log: np.ndarray,
        mean_emb: pd.DataFrame,
    ) -> pd.DataFrame:
        del y_log
        refs = references.astype(str).values
        has_img = np.array([r in mean_emb.index for r in refs], dtype=bool)
        self.pca_ = PCA(n_components=self.n_components, random_state=self.random_state).fit(
            mean_emb.loc[refs[has_img]].to_numpy(dtype=np.float32)
        )
        return self.transform(references, mean_emb)

    def transform(self, references: pd.Series, mean_emb: pd.DataFrame) -> pd.DataFrame:
        refs = references.astype(str).values
        has_img = np.array([r in mean_emb.index for r in refs], dtype=bool)
        Z = np.zeros((len(refs), self.n_components), dtype=np.float32)
        if self.pca_ is not None and has_img.any():
            Z[has_img] = self.pca_.transform(
                mean_emb.loc[refs[has_img]].to_numpy(dtype=np.float32)
            ).astype(np.float32)

        out = pd.DataFrame(Z, columns=self.col_names_, index=references.index)
        out.insert(0, "has_images", has_img.astype(np.float32))
        return out
