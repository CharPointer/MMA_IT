"""
Visų nekilnojamojo turto objektų (mokymo ir testavimo) nuotraukų įterpimų išskyrimas ir kešavimas.

Pavyzdžiai:
    python extract_embeddings.py --encoder clip-vit-b32
    python extract_embeddings.py --encoder siglip-base --batch-size 128
    python extract_embeddings.py --encoder dinov2-base --img-root /kaggle/input/dataset/images
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from ml.config import (
    DEFAULT_EMB_DIR,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    ENCODER_SPECS,
    MAX_IMGS_PER_PROPERTY,
    resolve_img_root,
)
from ml.embeddings import (
    _forward_vision_features,
    cache_paths,
    get_device,
    load_vision_encoder,
)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def collect_image_paths(references: list[str], img_root: Path, max_imgs: int) -> pd.DataFrame:
    """Surenka iki max_imgs nuotraukų kelių kiekvienam objekto Reference ID."""
    rows = []
    for ref in tqdm(references, desc="Tikrinami nuotraukų aplankai"):
        folder = img_root / ref
        if folder.is_dir():
            files = sorted(
                f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS)
            )
            for fname in files[:max_imgs]:
                rows.append((ref, str(folder / fname)))
    return pd.DataFrame(rows, columns=["Reference", "path"])


class ImageFileDataset(Dataset):
    """Dataset klasė greitam nuotraukų užkrovimui ir paruošimui."""

    def __init__(self, img_df: pd.DataFrame, processor, fallback_size: tuple[int, int]):
        self.paths = img_df["path"].tolist()
        self.processor = processor
        self.fallback_size = fallback_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            with Image.open(self.paths[idx]) as img:
                rgb = img.convert("RGB")
                pv = self.processor(images=rgb, return_tensors="pt")["pixel_values"][0]
            return pv, True
        except Exception:
            h, w = self.fallback_size
            return torch.zeros(3, h, w, dtype=torch.float32), False


def main():
    parser = argparse.ArgumentParser(
        description="Išskiria ir išsaugo vaizdų įterpimus visiems mokymo ir testavimo objektams."
    )
    parser.add_argument(
        "--encoder",
        choices=list(ENCODER_SPECS.keys()),
        default="clip-vit-b32",
        help="Pasirinktas iš anksto apmokytas vaizdų koduotojas.",
    )
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--img-root", type=Path, default=None)
    parser.add_argument("--emb-dir", type=Path, default=DEFAULT_EMB_DIR)
    parser.add_argument("--max-imgs", type=int, default=MAX_IMGS_PER_PROPERTY)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    emb_dir = Path(args.emb_dir)
    emb_dir.mkdir(parents=True, exist_ok=True)
    p_embs, p_valid, p_df = cache_paths(emb_dir, args.encoder)

    if not args.overwrite and p_embs.exists() and p_valid.exists() and p_df.exists():
        print(f"* Kešuoti '{args.encoder}' įterpimai jau egzistuoja aplanke {emb_dir}.")
        print("  Norėdami perskaičiuoti, pridėkite --overwrite.")
        return

    img_root = resolve_img_root(args.img_root)
    if not img_root.is_dir():
        raise FileNotFoundError(f"Nerastas nuotraukų katalogas: {img_root}")

    refs = []
    for csv_path, label in [(args.train_csv, "mokymo"), (args.test_csv, "testavimo")]:
        if csv_path.exists():
            part = pd.read_csv(csv_path, usecols=["Reference"])
            part_refs = part["Reference"].astype(str).tolist()
            refs.extend(part_refs)
            print(f"* Įkelti {label} objektai iš {csv_path.name}: {len(part_refs)}")

    unique_refs = list(dict.fromkeys(refs))
    print(f"* Iš viso unikalių objektų: {len(unique_refs)}")

    img_df = collect_image_paths(unique_refs, img_root, args.max_imgs)
    print(
        f"* Rasta {len(img_df):,} nuotraukų ({img_df['Reference'].nunique():,} objektų) "
        f"kataloge {img_root}"
    )

    device = get_device()
    spec = ENCODER_SPECS[args.encoder]
    print(f"* Kraunamas koduotojas: {spec['display_name']} ({spec['hf_name']}) -> {device}")
    model, processor = load_vision_encoder(args.encoder, device=device)
    model_dtype = next(model.parameters()).dtype

    # Nustatome tikėtiną paveikslėlio dydį klaidingų failų atvejui
    dummy = processor(images=Image.new("RGB", (224, 224)), return_tensors="pt")["pixel_values"]
    fallback_size = (int(dummy.shape[-2]), int(dummy.shape[-1]))

    dataset = ImageFileDataset(img_df, processor, fallback_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
    )

    embs_list, valid_list = [], []
    with torch.no_grad():
        for x, ok in tqdm(loader, desc=f"Skaičiuojami įterpimai ({spec['display_name']})"):
            x = x.to(device=device, dtype=model_dtype, non_blocking=True)
            feats = _forward_vision_features(model, x, spec["kind"])
            embs_list.append(feats.cpu().numpy())
            valid_list.append(ok.numpy())

    embs = np.concatenate(embs_list, axis=0).astype(np.float32)
    valid = np.concatenate(valid_list, axis=0).astype(bool)

    np.save(p_embs, embs)
    np.save(p_valid, valid)
    img_df.to_csv(p_df, index=False)

    print(f"* Išsaugota: {p_embs} (forma: {embs.shape}, tinkamos: {valid.sum():,}/{len(valid):,})")
    print(f"* Nuotraukų indeksas: {p_df}")


if __name__ == "__main__":
    main()
