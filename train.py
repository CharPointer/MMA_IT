import os, numpy as np, pandas as pd, torch
from PIL import Image
from tqdm.auto import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPModel, CLIPProcessor
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

CSV_PATH = "/kaggle/working/training_data.csv"
IMG_ROOT = "/kaggle/input/datasets/c4rn1v0r3/spanish-real-estate-images"
MAX_IMGS = 10
N_PCA = 8

print("* Loading CSV...")
df = pd.read_csv(CSV_PATH)
print(f"    {len(df)} rows")

CACHE_EMBS, CACHE_VALID, CACHE_IMGS = "img_embs.npy", "img_valid.npy", "img_df.csv"

if all(os.path.exists(p) for p in [CACHE_EMBS, CACHE_VALID, CACHE_IMGS]):
    print("* Found cached embeddings, loading from disk (skipping scan and CLIP)...")
    embs = np.load(CACHE_EMBS)
    valid = np.load(CACHE_VALID)
    img_df = pd.read_csv(CACHE_IMGS, dtype={"Reference": str})
    print(f"    loaded: {embs.shape}, {(~valid).sum()} unreadable images")
else:
    print("* Listing image files per property...")
    rows = []
    for ref in tqdm(df["Reference"].astype(str), desc="Scanning folders"):
        folder = os.path.join(IMG_ROOT, ref)
        if os.path.isdir(folder):
            files = sorted(f for f in os.listdir(folder)
                           if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
            rows += [(ref, os.path.join(folder, f)) for f in files[:MAX_IMGS]]
    img_df = pd.DataFrame(rows, columns=["Reference", "path"])
    print(f"    {len(img_df)} images across {img_df.Reference.nunique()} properties")

    print("* Embedding images with CLIP (this is the slow step)...")
    device = "cuda"
    name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(name).half().to(device).eval()
    proc = CLIPProcessor.from_pretrained(name)

    class ImgDS(Dataset):
        def __len__(self): return len(img_df)
        def __getitem__(self, i):
            try:
                img = Image.open(img_df.path[i]).convert("RGB")
                return proc(images=img, return_tensors="pt")["pixel_values"][0], True
            except Exception:
                return torch.zeros(3, 224, 224), False

    loader = DataLoader(ImgDS(), batch_size=128, num_workers=4)
    embs, valid = [], []
    with torch.no_grad():
        for x, ok in tqdm(loader, desc="Embedding batches"):
            e = model.get_image_features(pixel_values=x.to(device).half())
            if not torch.is_tensor(e):
                e = e.pooler_output
            embs.append(torch.nn.functional.normalize(e, dim=-1).float().cpu())
            valid.append(ok)
    embs = torch.cat(embs).numpy()
    valid = torch.cat(valid).numpy()
    np.save(CACHE_EMBS, embs); np.save(CACHE_VALID, valid)
    img_df.to_csv(CACHE_IMGS, index=False)
    print(f"    done: {embs.shape}, {(~valid).sum()} unreadable images skipped")


print("* Mean-pooling to one vector per property...")
emb_df = pd.DataFrame(embs[valid], index=img_df.Reference[valid].values)
obj_emb = emb_df.groupby(level=0).mean()       # rows = Reference, 512 columns
print(f"    {obj_emb.shape[0]} properties with embeddings")

print("* Splitting and running PCA (fit on train only)...")
df["Reference"] = df["Reference"].astype(str)
df["has_images"] = df["Reference"].isin(obj_emb.index).astype(int)
df["logPrice"] = np.log1p(df["Price"])
train, val = train_test_split(df, test_size=0.2, random_state=0)

train_with_imgs = train[train.has_images == 1].Reference
pca = PCA(n_components=N_PCA, random_state=0).fit(obj_emb.loc[train_with_imgs])
print(f"    variance kept: {pca.explained_variance_ratio_.sum():.1%}")
Z = pd.DataFrame(pca.transform(obj_emb), index=obj_emb.index).add_prefix("img_")

def add_img_features(d):
    out = d.merge(Z, left_on="Reference", right_index=True, how="left")
    img_cols = [c for c in out.columns if c.startswith("img_")]
    out[img_cols] = out[img_cols].fillna(0)
    return out

train_i, val_i = add_img_features(train), add_img_features(val)
img_cols = [c for c in train_i.columns if c.startswith("img_")]
tab_cols = [c for c in df.columns
            if c not in ["Price", "logPrice", "Reference", "has_images"]]

print("* Training random forests and comparing...")
for label, cols in [("tabular only", tab_cols),
                    ("tabular + images", tab_cols + ["has_images"] + img_cols)]:
    rf = RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=0)
    rf.fit(train_i[cols], train_i["logPrice"])
    pred = np.expm1(rf.predict(val_i[cols]))
    mae = mean_absolute_error(val_i["Price"], pred)
    print(f"    {label:18s} val MAE: {mae:,.0f} EUR")

from sklearn.model_selection import KFold, cross_val_predict
train_i = add_img_features(train)
kf = KFold(5, shuffle=True, random_state=0)
for label, cols in [("tabular", tab_cols), ("tab+img", tab_cols + ["has_images"] + img_cols)]:
    rf = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=0)
    pred = np.expm1(cross_val_predict(rf, train_i[cols], train_i["logPrice"], cv=kf))
    errs = np.abs(train_i["Price"].to_numpy() - pred)
    print(
        label,
        f"MAE {errs.mean():,.0f}",
        [f"{errs[i].mean():,.0f}" for _, i in kf.split(train_i)],
    )