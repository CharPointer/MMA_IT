"""
Galutinio pasirinkto modelio mokymas ant viso mokymo rinkinio (training_data.csv) ir išsaugojimas.

Pavyzdžiai:
    python train.py --model hgbr --img-mode ridge_oof --encoder clip-vit-b32
    python train.py --model nn_medium --img-mode attention --encoder siglip-base --epochs 60
    python train.py --model rf --img-mode ridge_oof --export-app-bundle
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.config import (
    ARTIFACTS_DIR,
    DEFAULT_EMB_DIR,
    DEFAULT_PCA_COMPONENTS,
    DEFAULT_TRAIN_CSV,
    ENCODER_SPECS,
    N_SPLITS,
    RANDOM_STATE,
    ROOT_DIR,
)
from ml.embeddings import PropertyEmbeddingStore, load_cached_embeddings
from ml.features import (
    ContinuousOnlyScaler,
    OOFImageRidgeExtractor,
    PCAImageExtractor,
    get_tabular_columns,
)
from ml.metrics import (
    aggregate_fold_metrics,
    compute_metrics,
    format_metrics_line,
    make_stratified_folds,
)
from ml.models import (
    NN_ARCHS,
    TABULAR_MODEL_LABELS,
    build_nn_estimator,
    build_tabular_estimator,
)

ALL_MODEL_KEYS = list(TABULAR_MODEL_LABELS.keys()) + list(NN_ARCHS.keys())


def _fit_bundle(
    df: pd.DataFrame,
    tab_cols: list[str],
    model_key: str,
    img_mode: str,
    encoder_key: str,
    store: PropertyEmbeddingStore | None,
    epochs: int,
    patience: int,
    batch_size: int,
    fast: bool,
) -> dict:
    y_log = df["logPrice"].to_numpy(dtype=np.float64)
    is_nn = model_key in NN_ARCHS

    if is_nn:
        use_images = img_mode == "attention"
        scaler = ContinuousOnlyScaler()
        X_arr = scaler.fit_transform(df[tab_cols])
        bags = store.get_bags(df["Reference"]) if (use_images and store is not None) else None

        nn_model = build_nn_estimator(
            nn_key=model_key,
            use_images=use_images,
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
        )
        nn_model.fit(X_arr, y_log.astype(np.float32), img_bags=bags)

        return {
            "model_key": model_key,
            "model_label": NN_ARCHS[model_key]["display_name"],
            "is_pytorch": True,
            "image_method": "attention" if use_images else "none",
            "encoder_key": encoder_key,
            "tab_cols": tab_cols,
            "final_cols": tab_cols,
            "scaler": scaler,
            "image_extractor": None,
            "nn_state": nn_model.to_cpu_state(),
        }

    # Lenteliniai modeliai (Ridge / RF / HGBR / LightGBM)
    X_full = df[tab_cols].copy()
    image_extractor = None

    if img_mode == "ridge_oof" and store is not None:
        image_extractor = OOFImageRidgeExtractor(random_state=RANDOM_STATE)
        img_feats = image_extractor.fit_transform_train(df["Reference"], y_log, store.mean_emb)
        X_full = pd.concat([X_full, img_feats], axis=1)
    elif img_mode == "pca" and store is not None:
        image_extractor = PCAImageExtractor(
            n_components=DEFAULT_PCA_COMPONENTS, random_state=RANDOM_STATE
        )
        img_feats = image_extractor.fit_transform_train(df["Reference"], y_log, store.mean_emb)
        X_full = pd.concat([X_full, img_feats], axis=1)

    final_cols = list(X_full.columns)
    scaler = None
    if model_key == "ridge":
        cont_cols = ["Bedrooms", "Bathrooms", "Indoor surface area", "Outdoor surface area"]
        if img_mode == "ridge_oof":
            cont_cols.append("img_ridge_log_price")
        elif img_mode == "pca":
            cont_cols.extend([f"img_{i}" for i in range(DEFAULT_PCA_COMPONENTS)])
        scaler = ContinuousOnlyScaler(continuous_cols=cont_cols)
        X_in = scaler.fit_transform(X_full)
    elif model_key == "lgbm":
        X_in = X_full.to_numpy(dtype=np.float32)
    else:
        X_in = X_full

    estimator = build_tabular_estimator(model_key, fast=fast)
    estimator.fit(X_in, y_log)

    return {
        "model_key": model_key,
        "model_label": TABULAR_MODEL_LABELS[model_key],
        "is_pytorch": False,
        "image_method": img_mode,
        "encoder_key": encoder_key,
        "tab_cols": tab_cols,
        "final_cols": final_cols,
        "scaler": scaler,
        "image_extractor": image_extractor,
        "estimator": estimator,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Apmoko pasirinktą modelį ant training_data.csv ir išsaugo prognozavimui."
    )
    parser.add_argument("--model", choices=ALL_MODEL_KEYS, default="hgbr")
    parser.add_argument(
        "--img-mode",
        choices=["none", "pca", "ridge_oof", "attention"],
        default="ridge_oof",
        help="Vaizdų panaudojimo būdas (NN modeliams: none arba attention; kitiems: none, pca, ridge_oof).",
    )
    parser.add_argument(
        "--encoder",
        choices=list(ENCODER_SPECS.keys()),
        default="clip-vit-b32",
    )
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--emb-dir", type=Path, default=DEFAULT_EMB_DIR)
    parser.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "best_model.joblib")
    parser.add_argument(
        "--export-app-bundle",
        action="store_true",
        help="Taip pat išsaugo rf.joblib šakniniame aplanke, kad app.py naudotų šį modelį.",
    )
    parser.add_argument("--skip-cv", action="store_true", help="Praleisti 5 dalių CV prieš galutinį mokymą.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    is_nn = args.model in NN_ARCHS
    if is_nn and args.img_mode in ("pca", "ridge_oof"):
        print("* Pastaba: NN modeliams automatiškai naudojamas 'attention' vaizdų režimas.")
        args.img_mode = "attention"
    elif not is_nn and args.img_mode == "attention":
        print("* Pastaba: Lenteliniams modeliams automatiškai naudojamas 'ridge_oof' vaizdų režimas.")
        args.img_mode = "ridge_oof"

    epochs = 12 if args.fast else args.epochs
    patience = 4 if args.fast else args.patience

    print(f"* Kraunami mokymo duomenys: {args.train_csv}")
    df = pd.read_csv(args.train_csv)
    df["Reference"] = df["Reference"].astype(str)
    df["logPrice"] = np.log1p(df["Price"])
    tab_cols = get_tabular_columns(df)

    store = None
    if args.img_mode != "none":
        enc_name = ENCODER_SPECS[args.encoder]["display_name"]
        print(f"* Kraunami vaizdų įterpimai ({enc_name})...")
        embs, valid, img_df = load_cached_embeddings(args.emb_dir, args.encoder)
        store = PropertyEmbeddingStore(embs, valid, img_df)

    if not args.skip_cv:
        from inference import PricePredictor

        print(f"* Vykdoma {N_SPLITS} dalių stratifikuota CV ({args.model}, vaizdai: {args.img_mode})...")
        folds = make_stratified_folds(df["Price"].to_numpy(), n_splits=N_SPLITS, random_state=RANDOM_STATE)
        fold_metrics = []
        for tr_idx, va_idx in folds:
            tr, va = df.iloc[tr_idx], df.iloc[va_idx]
            bundle = _fit_bundle(
                tr, tab_cols, args.model, args.img_mode, args.encoder,
                store, epochs, patience, args.batch_size, args.fast,
            )
            pred_log = PricePredictor(bundle).predict_log_dataframe(va, store=store)
            fold_metrics.append(compute_metrics(va["Price"].to_numpy(), pred_log))
        summary = aggregate_fold_metrics(fold_metrics)
        print(f"  CV rezultatas -> {format_metrics_line(summary)}")

    print(f"* Galutinis mokymas ant visų {len(df):,} mokymo įrašų...")
    final_bundle = _fit_bundle(
        df, tab_cols, args.model, args.img_mode, args.encoder,
        store, epochs, patience, args.batch_size, args.fast,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"predictor_bundle": final_bundle}, out_path, compress=3)
    print(f"* Modelis išsaugotas: {out_path}")

    if args.export_app_bundle:
        app_path = ROOT_DIR / "rf.joblib"
        # app.py tikisi raktų 'model' ir 'pca' -> paduodame final_bundle kaip 'model',
        # o inference.predict() jį atpažįsta automatiškai!
        joblib.dump({"model": final_bundle, "pca": None}, app_path, compress=3)
        print(f"* Eksportuota svetainei (app.py): {app_path}")


if __name__ == "__main__":
    main()
