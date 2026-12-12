import os, numpy as np, pandas as pd, torch, joblib
from PIL import Image
from tqdm.auto import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPModel, CLIPProcessor
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

CSV_PATH = "training_data.csv"
IMG_ROOT = "images"
MAX_IMGS, N_PCA = 10, 16
CACHE_EMBS, CACHE_VALID, CACHE_IMGS = "img_embs.npy", "img_valid.npy", "img_df.csv"

print("* Loading CSV...")
df = pd.read_csv(CSV_PATH)
df["Reference"] = df["Reference"].astype(str)
df["logPrice"] = np.log1p(df["Price"])
print(f"    {len(df)} rows")


if all(os.path.exists(p) for p in [CACHE_EMBS, CACHE_VALID, CACHE_IMGS]):
    print("* Loading cached embeddings...")
    embs, valid = np.load(CACHE_EMBS), np.load(CACHE_VALID)
    img_df = pd.read_csv(CACHE_IMGS, dtype={"Reference": str})
else:
    print("* Listing image files...")
    rows = []
    for ref in tqdm(df["Reference"], desc="Scanning folders"):
        folder = os.path.join(IMG_ROOT, ref)
        if os.path.isdir(folder):
            files = sorted(f for f in os.listdir(folder)
                           if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
            rows += [(ref, os.path.join(folder, f)) for f in files[:MAX_IMGS]]
    img_df = pd.DataFrame(rows, columns=["Reference", "path"])

    print("* Embedding images with CLIP...")
    name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(name).half().to("cuda").eval()
    proc = CLIPProcessor.from_pretrained(name)

    class ImgDS(Dataset):
        def __len__(self): return len(img_df)
        def __getitem__(self, i):
            try:
                img = Image.open(img_df.path[i]).convert("RGB")
                return proc(images=img, return_tensors="pt")["pixel_values"][0], True
            except Exception:
                return torch.zeros(3, 224, 224), False

    embs, valid = [], []
    with torch.no_grad():
        for x, ok in tqdm(DataLoader(ImgDS(), batch_size=128, num_workers=4), desc="Embedding"):
            e = model.get_image_features(pixel_values=x.to("cuda").half())
            if not torch.is_tensor(e):
                e = e.pooler_output
            embs.append(torch.nn.functional.normalize(e, dim=-1).float().cpu())
            valid.append(ok)
    embs, valid = torch.cat(embs).numpy(), torch.cat(valid).numpy()
    np.save(CACHE_EMBS, embs); np.save(CACHE_VALID, valid); img_df.to_csv(CACHE_IMGS, index=False)


print("* Mean-pooling per property...")
obj_emb = pd.DataFrame(embs[valid], index=img_df.Reference[valid].values).groupby(level=0).mean()
df["has_images"] = df["Reference"].isin(obj_emb.index).astype(int)
df = df.reset_index(drop=True)
tab_cols = [c for c in df.columns if c not in ["Price", "logPrice", "Reference", "has_images"]]

def build_features(fit_df, frames):
    pca = PCA(n_components=N_PCA, random_state=0).fit(
        obj_emb.loc[fit_df.loc[fit_df.has_images == 1, "Reference"]])
    Z = pd.DataFrame(pca.transform(obj_emb), index=obj_emb.index).add_prefix("img_")
    out = []
    for f in frames:
        o = f.merge(Z, left_on="Reference", right_index=True, how="left")
        o[Z.columns] = o[Z.columns].fillna(0)
        out.append(o)
    return pca, out, list(Z.columns)

def make_rf():
    return RandomForestRegressor(n_estimators=50, min_samples_leaf=5, n_jobs=-1, random_state=0)

print("* Cross-validating...")
cv = {"tabular only": [], "tabular + images": []}
for tr_idx, va_idx in tqdm(list(KFold(5, shuffle=True, random_state=0).split(df)), desc="Folds"):
    tr, va = df.iloc[tr_idx], df.iloc[va_idx]
    _, (tr_i, va_i), img_cols = build_features(tr, [tr, va])
    for label, cols in [("tabular only", tab_cols),
                        ("tabular + images", tab_cols + ["has_images"] + img_cols)]:
        rf = make_rf().fit(tr_i[cols], tr_i["logPrice"])
        cv[label].append(mean_absolute_error(va_i["Price"], np.expm1(rf.predict(va_i[cols]))))
for label, maes in cv.items():
    print(f"    {label:18s} CV MAE: {np.mean(maes):,.0f} ± {np.std(maes):,.0f} EUR")

print("* Final fit on all data...")
pca, (df_i,), img_cols = build_features(df, [df])
final_cols = tab_cols + ["has_images"] + img_cols
rf = make_rf().fit(df_i[final_cols], df_i["logPrice"])
joblib.dump({"model": rf, "pca": pca, "final_cols": final_cols}, "rf.joblib", compress=3)
print("* Saved model, PCA and column list")